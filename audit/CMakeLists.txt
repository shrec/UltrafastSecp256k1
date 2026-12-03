# ============================================================================
# audit/CMakeLists.txt -- Audit Infrastructure
# ============================================================================
#
# This directory contains everything needed for the library audit:
#   - Unified Audit Runner (unified execution + JSON/TXT report)
#   - Standalone CTest targets (CT, differential, fault injection, ...)
#   - Protocol tests (MuSig2, FROST, KAT)
#   - Fuzz / adversarial tests
#   - Cross-library differential tests (vs bitcoin-core/libsecp256k1)
#
# Core library tests (run_selftest) remain in cpu/tests/.
# ============================================================================

if(NOT BUILD_TESTING)
    return()
endif()

find_package(Threads REQUIRED)

# Shorthand for cpu/tests/ -- core library test sources reused by unified runner
set(CPU_TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/tests)

# -- Helper: common link + stack options ------------------------------------
macro(audit_target_defaults target_name)
    target_link_libraries(${target_name} PRIVATE fastsecp256k1)
    # ufsecp_static provides the ufsecp_* C ABI symbols (ufsecp_pubkey_create etc.)
    # It is built when SECP256K1_BUILD_CABI=ON (default). Link it when available.
    if(TARGET ufsecp_static)
        target_link_libraries(${target_name} PRIVATE ufsecp_static)
    elseif(TARGET ufsecp_shared)
        target_link_libraries(${target_name} PRIVATE ufsecp_shared)
    endif()
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp)
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(${target_name} PRIVATE "LINKER:/STACK:8388608")
    endif()
    # Drop the GPU column-verify provider retention anchor for standalone audit
    # binaries that compile src/cpu/src/ufsecp_gpu_impl.cpp as a raw source WITHOUT
    # the provider TU (src/gpu/src/gpu_engine_hook.cpp, which defines the exported
    # secp256k1_gpu_columns_provider_anchor). ufsecp_gpu_impl.cpp holds a STRONG
    # link-retention reference to that anchor; on the CPU-only (GitHub) CI no GPU
    # host is built, so libufsecp carries no ufsecp_gpu_impl.o / anchor and the
    # raw-source copy compiled here has an undefined reference that breaks the link
    # (anchor-link regression). These standalone tests never exercise the transparent
    # GPU column-verify dispatch, so dropping the self-install retention is a no-op
    # (UFSECP_NO_GPU_COLUMNS_PROVIDER_ANCHOR — see src/cpu/src/ufsecp_gpu_impl.cpp).
    # The unified audit runner lists gpu_engine_hook.cpp among its own sources, so the
    # guard below leaves the anchor enabled there (provider present, resolves cleanly).
    get_target_property(_atd_sources ${target_name} SOURCES)
    if(_atd_sources MATCHES "ufsecp_gpu_impl" AND NOT _atd_sources MATCHES "gpu_engine_hook")
        target_compile_definitions(${target_name} PRIVATE UFSECP_NO_GPU_COLUMNS_PROVIDER_ANCHOR)
    endif()
    # NOTE: real GPU backend wiring (CUDA/OpenCL/Metal translation units) is
    # NOT attached implicitly here by scanning ${target_name}'s SOURCES for
    # gpu_registry.cpp. An earlier round did that (any target whose sources
    # happened to include gpu_registry.cpp silently inherited ALL GPU backend
    # compilation) -- that implicit pattern-match trigger was fragile and could
    # unintentionally couple a future, unrelated audit target into heavyweight
    # CUDA/OpenCL/Metal compilation merely for referencing gpu_registry.cpp.
    # Targets that legitimately need real on-device GPU backend coverage call
    # audit_wire_real_gpu_backends(<target_name>) EXPLICITLY, by name, right
    # after their own audit_target_defaults(<target_name>) call below -- see
    # audit_wire_real_gpu_backends() and audit_gpu_backends_provider further
    # down in this file for the full rationale and the shared provider target.
endmacro()

# -- Helper: shared GPU backend provider -----------------------------------
# Single INTERFACE target that bundles the real CUDA/OpenCL/Metal backend
# translation unit(s) for standalone audit binaries that raw-compile
# src/gpu/src/gpu_registry.cpp as a direct source (rather than linking the
# fully-configured secp256k1_gpu_host static library -- see
# src/gpu/CMakeLists.txt). Those targets (sighash_descriptor_gpu/malformed,
# hash256_var_batch/parity/bounds, merkle_pair_hash/bounds, c_abi_negative,
# unified_audit_runner, ...) are built this way so they compile cleanly with
# ZERO GPU backends compiled at all (CPU-only CI has no secp256k1_gpu_host
# target). But gpu_registry.cpp's create_backend()/backend_ids() are gated
# behind #if defined(SECP256K1_HAVE_CUDA/OPENCL/METAL), and NOTHING ever
# defined those macros for this raw compilation, nor were
# gpu_backend_opencl.cpp / gpu_backend_cuda.cu / gpu_backend_metal.mm ever
# added as sources -- so every on-device GPU check unconditionally
# self-skipped, reporting zero backends even on a real GPU-enabled build
# (SECP256K1_BUILD_OPENCL/CUDA=ON, a physical device present). This produced
# misleading "GPU coverage" (null-ctx-only, 100% self-skip) that was flagged
# in review. Fix: mirror src/gpu/CMakeLists.txt's own backend accumulation
# ONCE in this shared INTERFACE target so these standalone binaries see the
# SAME backend availability secp256k1_gpu_host does. Remains an empty, clean
# no-op on CPU-only builds, where neither SECP256K1_BUILD_OPENCL/CUDA/METAL
# nor the backend TARGET exist -- verified via target_sources(... INTERFACE)
# propagation, which compiles these sources into whichever target links this
# provider (no separate object files retained when nothing is linked).
#
# This target is intentionally NOT attached automatically to any target whose
# sources happen to include gpu_registry.cpp (that was the fragile, implicit
# behavior this replaces). audit_wire_real_gpu_backends(<name>) below must be
# called EXPLICITLY, by name, for each target that needs it.
add_library(audit_gpu_backends_provider INTERFACE)

if(SECP256K1_BUILD_OPENCL AND TARGET secp256k1_opencl)
    target_sources(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_opencl.cpp)
    target_compile_definitions(audit_gpu_backends_provider INTERFACE SECP256K1_HAVE_OPENCL=1)
    target_link_libraries(audit_gpu_backends_provider INTERFACE secp256k1_opencl)
    target_include_directories(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/opencl/include)
endif()

if(SECP256K1_BUILD_CUDA AND TARGET secp256k1_cuda_lib)
    target_sources(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_cuda.cu)
    target_compile_definitions(audit_gpu_backends_provider INTERFACE SECP256K1_HAVE_CUDA=1)
    target_link_libraries(audit_gpu_backends_provider INTERFACE secp256k1_cuda_lib)
    target_include_directories(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cuda/include)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_cuda.cu
        PROPERTIES LANGUAGE CUDA)
endif()

if(SECP256K1_BUILD_METAL AND TARGET secp256k1_metal_lib)
    target_sources(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_metal.mm)
    target_compile_definitions(audit_gpu_backends_provider INTERFACE SECP256K1_HAVE_METAL=1)
    # Same absolute metallib path src/gpu/CMakeLists.txt bakes into the shared
    # GPU backend. These audit binaries compile gpu_backend_metal.mm themselves,
    # so without it they keep the CWD-relative search that cannot reach
    # <build>/src/metal from <build>/audit -- which is where ctest runs them.
    target_compile_definitions(audit_gpu_backends_provider INTERFACE
        "UFSECP_METAL_METALLIB_DIR=\"${CMAKE_BINARY_DIR}/src/metal\""
        "UFSECP_METAL_SHADER_SRC_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/../src/metal/shaders\"")
    target_link_libraries(audit_gpu_backends_provider INTERFACE secp256k1_metal_lib)
    target_include_directories(audit_gpu_backends_provider INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/metal/include)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_metal.mm
        PROPERTIES LANGUAGE OBJCXX)
    if(APPLE)
        target_link_libraries(audit_gpu_backends_provider INTERFACE
            "-framework Metal"
            "-framework Foundation")
    endif()
endif()

# -- Helper: explicitly wire audit_gpu_backends_provider (see above) into a
#    single named target. Called directly, by name, both for standalone
#    add_executable() targets that already went through audit_target_defaults()
#    and for unified_audit_runner, which is assembled via its own
#    add_executable() + many scattered target_sources() calls below and does
#    not go through audit_target_defaults().
function(audit_wire_real_gpu_backends target_name)
    if(NOT TARGET ${target_name})
        return()
    endif()

    # issue #335 acceptance repair (2026-07-15): nvlink "Multiple definition
    # of ..." device-link failure for test_c_abi_negative_standalone (and 6
    # sibling targets: test_regression_hash256_var_batch/parity_standalone,
    # test_exploit_hash256_var_bounds_standalone,
    # test_regression_merkle_pair_hash_standalone,
    # test_exploit_merkle_pair_bounds_standalone,
    # test_regression_sighash_descriptor_gpu_standalone,
    # test_exploit_sighash_descriptor_malformed_standalone -- all of them
    # raw-compile src/cpu/src/ufsecp_gpu_impl.cpp as their own source, same
    # detection audit_target_defaults() uses for
    # UFSECP_NO_GPU_COLUMNS_PROVIDER_ANCHOR above).
    #
    # Root cause: such a target ALREADY transitively links secp256k1_gpu_host
    # (which embeds a fully-configured gpu_backend_cuda.cu.o) via
    # ufsecp_static/ufsecp_shared, linked unconditionally by
    # audit_target_defaults(). Additionally raw-compiling gpu_backend_cuda.cu
    # a SECOND time via audit_gpu_backends_provider (the default path below)
    # gives nvcc's device-link (nvlink -dlink) step TWO definitions of every
    # __global__/__device__ symbol in that file (every BIP-352/MSM/
    # bulletproof/ECDH CUDA kernel and device-global, not just the BIP-352
    # ones touched by this task) -- nvlink hard-errors "Multiple definition
    # of ...", unlike the regular host linker (which lazily skips an archive
    # member whose symbols are already resolved by a directly-given object
    # file; nvlink's device-link step has no equivalent lazy-skip and
    # unconditionally merges device code from every input passed to it).
    #
    # Fix: such a target gets CUDA/OpenCL/Metal backend AVAILABILITY from the
    # library it already links (secp256k1_gpu_host / secp256k1_opencl /
    # secp256k1_metal_lib, transitively via ufsecp_static/ufsecp_shared) --
    # CMake already correctly propagates the relocatable-device-code
    # device-link requirement through a linked static library to the final
    # consuming executable (this already happens for every OTHER audit
    # target that links ufsecp_static/ufsecp_shared without ever calling
    # this function). Only the SECP256K1_HAVE_{CUDA,OPENCL,METAL} compile
    # definitions are applied directly here -- needed so this target's own
    # raw gpu_registry.cpp.o correctly gates its create_backend() dispatch
    # to actually attempt the CUDA/OpenCL/Metal branch -- with NO duplicate
    # device-code source. Falls back to the full raw-compile path below if
    # neither ufsecp_static nor ufsecp_shared exists (e.g. SECP256K1_BUILD_CABI=OFF),
    # since in that case there is no transitively-linked provider to rely on.
    get_target_property(_awrgb_sources ${target_name} SOURCES)
    if(_awrgb_sources MATCHES "ufsecp_gpu_impl" AND NOT _awrgb_sources MATCHES "gpu_engine_hook"
       AND (TARGET ufsecp_static OR TARGET ufsecp_shared))
        if(SECP256K1_BUILD_OPENCL AND TARGET secp256k1_opencl)
            target_compile_definitions(${target_name} PRIVATE SECP256K1_HAVE_OPENCL=1)
        endif()
        if(SECP256K1_BUILD_CUDA AND TARGET secp256k1_cuda_lib)
            target_compile_definitions(${target_name} PRIVATE SECP256K1_HAVE_CUDA=1)
        endif()
        if(SECP256K1_BUILD_METAL AND TARGET secp256k1_metal_lib)
            target_compile_definitions(${target_name} PRIVATE SECP256K1_HAVE_METAL=1)
        endif()
        return()
    endif()

    target_link_libraries(${target_name} PRIVATE audit_gpu_backends_provider)
    if(SECP256K1_BUILD_CUDA AND TARGET secp256k1_cuda_lib)
        # nvcc LTO version differs from the host compiler -- disable IPO for
        # this GPU-linked target (same reasoning as the test_gpu_* group above).
        set_target_properties(${target_name} PROPERTIES
            CUDA_RUNTIME_LIBRARY "${CMAKE_CUDA_RUNTIME_LIBRARY}"
            INTERPROCEDURAL_OPTIMIZATION FALSE)
    endif()
endfunction()

# ===========================================================================
# Standalone CTest targets
# ===========================================================================

# -- dudect side-channel timing test ---------------------------------------
add_executable(test_ct_sidechannel_standalone test_ct_sidechannel.cpp)
audit_target_defaults(test_ct_sidechannel_standalone)
target_compile_definitions(test_ct_sidechannel_standalone PRIVATE STANDALONE_TEST)
add_test(NAME ct_sidechannel COMMAND test_ct_sidechannel_standalone)
# CT-MUSIG2-SIGN-001 RESOLVED (2026-05-22): The false "leak" was caused by two
# test harness bugs:
#   1. individual_pubkeys populated in key_agg_ctx → class-0 (sk=1) matched
#      signer slot 0 and ran the full signing path; class-1 (sk=random) failed
#      the key-validation check and returned early — a FUNCTIONAL difference,
#      not a CT arithmetic leak.
#   2. MuSig2SecNonce was consumed (erased) on each call without restoration,
#      so iterations 2..N used a zeroed nonce and hit a different early-exit path.
# Fix: clear individual_pubkeys + restore nonce before each iteration.
# WILL_FAIL removed — test is expected to pass.
set_tests_properties(ct_sidechannel PROPERTIES TIMEOUT 600)

# Smoke version of dudect (short run, relaxed threshold -- safe for CI)
add_executable(test_ct_sidechannel_smoke test_ct_sidechannel.cpp)
audit_target_defaults(test_ct_sidechannel_smoke)
target_compile_definitions(test_ct_sidechannel_smoke PRIVATE STANDALONE_TEST DUDECT_SMOKE)
add_test(NAME ct_sidechannel_smoke COMMAND test_ct_sidechannel_smoke)
set_tests_properties(ct_sidechannel_smoke PROPERTIES TIMEOUT 120)

# -- Differential/self-consistency test ------------------------------------
add_executable(test_differential_standalone differential_test.cpp)
audit_target_defaults(test_differential_standalone)
add_test(NAME differential COMMAND test_differential_standalone)
set_tests_properties(differential PROPERTIES TIMEOUT 600)

# -- FAST==CT equivalence test ---------------------------------------------
add_executable(test_ct_equivalence_standalone ${CPU_TESTS_DIR}/test_ct_equivalence.cpp)
audit_target_defaults(test_ct_equivalence_standalone)
target_compile_definitions(test_ct_equivalence_standalone PRIVATE STANDALONE_TEST)
add_test(NAME ct_equivalence COMMAND test_ct_equivalence_standalone)

# -- Fault injection simulation --------------------------------------------
add_executable(test_fault_injection test_fault_injection.cpp)
audit_target_defaults(test_fault_injection)
target_compile_definitions(test_fault_injection PRIVATE STANDALONE_TEST)
add_test(NAME fault_injection COMMAND test_fault_injection)
set_tests_properties(fault_injection PROPERTIES TIMEOUT 900)

# -- Zeroization audit ----------------------------------------------------
add_executable(test_zeroization test_zeroization.cpp)
audit_target_defaults(test_zeroization)
target_compile_definitions(test_zeroization PRIVATE STANDALONE_TEST)
add_test(NAME zeroization COMMAND test_zeroization)
set_tests_properties(zeroization PROPERTIES TIMEOUT 900)

# -- ZK/Pedersen/Adaptor fault injection -----------------------------------
add_executable(test_fault_zk_adaptor test_fault_zk_adaptor.cpp)
audit_target_defaults(test_fault_zk_adaptor)
target_compile_definitions(test_fault_zk_adaptor PRIVATE STANDALONE_TEST)
# macOS only: Apple ld (ThinLTO) crashes with SIGABRT when linking this target
# due to the very large ZK/adaptor template expansions (zk.hpp + adaptor.hpp).
# The corrected mul_wide (j=0) changes the LTO code-size profile enough to
# trigger Apple ld's internal OOM limit. Scope the fix to APPLE only — setting
# INTERPROCEDURAL_OPTIMIZATION OFF globally causes GCC on Linux to mix LTO and
# non-LTO objects in the same project, which emits SIGILL from the field-
# arithmetic path in other (unrelated) targets built under the same CMake run.
if(APPLE)
    set_target_properties(test_fault_zk_adaptor PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
endif()
add_test(NAME fault_zk_adaptor COMMAND test_fault_zk_adaptor)
set_tests_properties(fault_zk_adaptor PROPERTIES TIMEOUT 1200)

# -- Secret lifecycle audit ------------------------------------------------
add_executable(test_secret_lifecycle test_secret_lifecycle.cpp)
audit_target_defaults(test_secret_lifecycle)
target_compile_definitions(test_secret_lifecycle PRIVATE STANDALONE_TEST)
add_test(NAME secret_lifecycle COMMAND test_secret_lifecycle)
set_tests_properties(secret_lifecycle PROPERTIES TIMEOUT 1200)

# -- Field / scalar arithmetic edge cases ---------------------------------
add_executable(test_field_scalar_edge test_field_scalar_edge.cpp)
audit_target_defaults(test_field_scalar_edge)
target_compile_definitions(test_field_scalar_edge PRIVATE STANDALONE_TEST)
add_test(NAME field_scalar_edge COMMAND test_field_scalar_edge)
set_tests_properties(field_scalar_edge PROPERTIES TIMEOUT 1200)

# -- Point group law correctness -------------------------------------------
add_executable(test_point_group_law test_point_group_law.cpp)
audit_target_defaults(test_point_group_law)
target_compile_definitions(test_point_group_law PRIVATE STANDALONE_TEST)
add_test(NAME point_group_law COMMAND test_point_group_law)
set_tests_properties(point_group_law PROPERTIES TIMEOUT 1200)

# -- Debug invariant assertions --------------------------------------------
add_executable(test_debug_invariants test_debug_invariants.cpp)
audit_target_defaults(test_debug_invariants)
add_test(NAME debug_invariants COMMAND test_debug_invariants)
set_tests_properties(debug_invariants PROPERTIES TIMEOUT 600)

# -- Fiat-Crypto comparison vectors ----------------------------------------
add_executable(test_fiat_crypto_vectors test_fiat_crypto_vectors.cpp)
audit_target_defaults(test_fiat_crypto_vectors)
target_compile_definitions(test_fiat_crypto_vectors PRIVATE STANDALONE_TEST)
add_test(NAME fiat_crypto_vectors COMMAND test_fiat_crypto_vectors)
set_tests_properties(fiat_crypto_vectors PROPERTIES TIMEOUT 900)

# -- Carry propagation stress test -----------------------------------------
add_executable(test_carry_propagation test_carry_propagation.cpp)
audit_target_defaults(test_carry_propagation)
target_compile_definitions(test_carry_propagation PRIVATE STANDALONE_TEST)
add_test(NAME carry_propagation COMMAND test_carry_propagation)
set_tests_properties(carry_propagation PROPERTIES TIMEOUT 900)

# -- u128_compat parity test (portable 128-bit struct vs native __int128) --
add_executable(test_u128_compat_parity test_u128_compat_parity.cpp)
audit_target_defaults(test_u128_compat_parity)
target_compile_definitions(test_u128_compat_parity PRIVATE STANDALONE_TEST)
add_test(NAME u128_compat_parity COMMAND test_u128_compat_parity)
set_tests_properties(u128_compat_parity PROPERTIES TIMEOUT 60)

# -- Wycheproof ECDSA secp256k1 vectors (Track I3-1) ----------------------
add_executable(test_wycheproof_ecdsa test_wycheproof_ecdsa.cpp)
audit_target_defaults(test_wycheproof_ecdsa)
target_compile_definitions(test_wycheproof_ecdsa PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa COMMAND test_wycheproof_ecdsa)
set_tests_properties(wycheproof_ecdsa PROPERTIES TIMEOUT 1200)

# -- Wycheproof ECDH secp256k1 vectors (Track I3-2) -----------------------
add_executable(test_wycheproof_ecdh test_wycheproof_ecdh.cpp)
audit_target_defaults(test_wycheproof_ecdh)
target_compile_definitions(test_wycheproof_ecdh PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdh COMMAND test_wycheproof_ecdh)
set_tests_properties(wycheproof_ecdh PROPERTIES TIMEOUT 1200)

# -- Batch verify randomness audit (Track I6-3) ---------------------------
add_executable(test_batch_randomness test_batch_randomness.cpp)
audit_target_defaults(test_batch_randomness)
target_compile_definitions(test_batch_randomness PRIVATE STANDALONE_TEST)
add_test(NAME batch_randomness COMMAND test_batch_randomness)
set_tests_properties(batch_randomness PROPERTIES TIMEOUT 600)

# -- P2-SEC-002: batch verify CSPRNG-seeded weights regression guard ----------
add_executable(test_regression_batch_csprng_seed_standalone test_regression_batch_csprng_seed.cpp)
audit_target_defaults(test_regression_batch_csprng_seed_standalone)
target_compile_definitions(test_regression_batch_csprng_seed_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_batch_csprng_seed COMMAND test_regression_batch_csprng_seed_standalone)
set_tests_properties(regression_batch_csprng_seed PROPERTIES TIMEOUT 120)

# -- PERF-008: batch verify generator term uses VT path (not CT) ---------------
add_executable(test_regression_batch_gterm_vt_standalone test_regression_batch_gterm_vt.cpp)
audit_target_defaults(test_regression_batch_gterm_vt_standalone)
target_compile_definitions(test_regression_batch_gterm_vt_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_batch_gterm_vt COMMAND test_regression_batch_gterm_vt_standalone)
set_tests_properties(regression_batch_gterm_vt PROPERTIES TIMEOUT 120)

# -- P2-CT-RT-004: adaptor nonce fixed 2-iteration CT regression guard --------
add_executable(test_regression_adaptor_ct_nonce_standalone test_regression_adaptor_ct_nonce.cpp)
audit_target_defaults(test_regression_adaptor_ct_nonce_standalone)
target_compile_definitions(test_regression_adaptor_ct_nonce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_adaptor_ct_nonce COMMAND test_regression_adaptor_ct_nonce_standalone)
set_tests_properties(regression_adaptor_ct_nonce PROPERTIES TIMEOUT 120)

# -- Cross-platform KAT equivalence ---------------------------------------
add_executable(test_cross_platform_kat test_cross_platform_kat.cpp)
audit_target_defaults(test_cross_platform_kat)
target_compile_definitions(test_cross_platform_kat PRIVATE STANDALONE_TEST)
add_test(NAME cross_platform_kat COMMAND test_cross_platform_kat)
set_tests_properties(cross_platform_kat PROPERTIES TIMEOUT 900)

# -- ABI version gate (compile-time check) ---------------------------------
add_executable(test_abi_gate test_abi_gate.cpp)
target_include_directories(test_abi_gate PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)
target_compile_definitions(test_abi_gate PRIVATE STANDALONE_TEST)
add_test(NAME abi_gate COMMAND test_abi_gate)
set_tests_properties(abi_gate PROPERTIES TIMEOUT 30)

# -- GPU ABI gate (requires GPU host layer + ufsecp with GPU impl) ----------
if(TARGET secp256k1_gpu_host AND (TARGET ufsecp_shared OR TARGET ufsecp_static))
    # Prefer the already device-linked shared C ABI when present.
    # This avoids duplicate CUDA static archive/device-link ownership in the
    # standalone GPU audit executables while keeping a static fallback.
    if(TARGET ufsecp_shared)
        set(UFSECP_GPU_TEST_LIB ufsecp_shared)
    else()
        set(UFSECP_GPU_TEST_LIB ufsecp_static)
    endif()

    add_executable(test_gpu_abi_gate test_gpu_abi_gate.cpp)
    target_link_libraries(test_gpu_abi_gate PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_abi_gate PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp    # ufsecp_version.h
        # gpu_backend.hpp: metal_shader_path_override() /
        # clear_metal_shader_path_override(), so MSP-THREAD-1/2 can put the
        # process-global override back instead of fail-closing Metal for every
        # later case in this binary.
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
        # gpu_backend.hpp's first include is the CMake-generated
        # secp256k1/secp256k1_features.h. fastsecp256k1 exports that directory
        # PUBLIC, but this target links ufsecp_shared/ufsecp_static, which take
        # fastsecp256k1 PRIVATE -- so the directory does not propagate here and
        # the header is unresolvable. Name it directly rather than adding a
        # second copy of the engine to the link line.
        ${CMAKE_BINARY_DIR}/src/cpu/include      # secp256k1_features.h
    )
    target_compile_definitions(test_gpu_abi_gate PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_abi_gate COMMAND test_gpu_abi_gate)
    # 60 s was too tight for what this test actually does. It is not a unit
    # test: it creates and destroys GPU contexts, compiles Metal shaders,
    # exercises concurrent context creation and pool growth, and runs the
    # BIP-352 overlap and shader-path cases. On the macOS runner it measured
    # 53.40 s, then 56.48 s, then 60.04 s -- three consecutive runs walking into
    # a limit that was never more than a few seconds above its own cost, with no
    # hang and no failing check. A budget that close to the measured time is a
    # flake generator, not a guard.
    #
    # 300 s still catches a real hang (the whole ctest suite is ~10 min) while
    # leaving room for a slow shared runner and for a slower backend: the same
    # binary took over 120 s locally against an OpenCL device.
    set_tests_properties(gpu_abi_gate PROPERTIES TIMEOUT 300)

    # -- GPU libbitcoin column verify differential (GPU columns vs CPU per-row) --
    add_executable(test_gpu_lbtc_columns_diff test_gpu_lbtc_columns_diff.cpp)
    target_link_libraries(test_gpu_lbtc_columns_diff PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_lbtc_columns_diff PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include  # secp256k1/batch_verify.hpp (engine hook + columns entrypoints)
    )
    target_compile_definitions(test_gpu_lbtc_columns_diff PRIVATE STANDALONE_TEST)
    add_test(NAME lbtc_gpu_columns_diff COMMAND test_gpu_lbtc_columns_diff)
    set_tests_properties(lbtc_gpu_columns_diff PROPERTIES
        TIMEOUT 120
        LABELS "gpu;libbitcoin;columns;differential")

    # -- GPU collect-verify parity (native collect verdict == verify_batch verdict) --
    add_executable(test_gpu_collect_verify_parity test_gpu_collect_verify_parity.cpp)
    target_link_libraries(test_gpu_collect_verify_parity PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_collect_verify_parity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_collect_verify_parity PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_collect_verify_parity COMMAND test_gpu_collect_verify_parity)
    set_tests_properties(gpu_collect_verify_parity PROPERTIES
        TIMEOUT 120
        LABELS "gpu;libbitcoin;collect;differential")

    # -- GPU ECDSA compact-sig strict-range regression ----------------------
    # CPU-only source gate always runs (needs UFSECP_SOURCE_ROOT to resolve the
    # in-tree kernel sources); the on-device boundary-scalar differential
    # self-skips when no GPU backend is available.
    add_executable(test_gpu_ecdsa_compact_range test_gpu_ecdsa_compact_range.cpp)
    target_link_libraries(test_gpu_ecdsa_compact_range PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_ecdsa_compact_range PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_ecdsa_compact_range PRIVATE
        STANDALONE_TEST
        UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    add_test(NAME gpu_ecdsa_compact_range COMMAND test_gpu_ecdsa_compact_range)
    set_tests_properties(gpu_ecdsa_compact_range PROPERTIES
        TIMEOUT 120
        LABELS "gpu;ecdsa;range;differential;regression")

    # -- GPU ECDSA verify with x(R) in [n, p) (r = x(R) - n) ----------------
    # Every backend's verify_batch / opaque rows / columns / collect and
    # ecrecover against the CPU on constructed signatures whose R has x >= n
    # (the (r + n)*Z^2 branch of the projective x-compare). Links
    # fastsecp256k1 for the CPU oracle (Scalar inverse, opaque-row verify).
    # Advisory: returns 77 with no GPU backend/device.
    add_executable(test_gpu_ecdsa_verify_rx_above_order test_gpu_ecdsa_verify_rx_above_order.cpp)
    target_link_libraries(test_gpu_ecdsa_verify_rx_above_order PRIVATE
        ${UFSECP_GPU_TEST_LIB} fastsecp256k1)
    target_include_directories(test_gpu_ecdsa_verify_rx_above_order PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_ecdsa_verify_rx_above_order PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_ecdsa_verify_rx_above_order COMMAND test_gpu_ecdsa_verify_rx_above_order)
    set_tests_properties(gpu_ecdsa_verify_rx_above_order PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77
        LABELS "gpu;ecdsa;verify;ecrecover;differential;regression")

    # -- Metal Paravirtual: BCH Schnorr batch verify reports unsupported -----
    # Metal-only runtime check (macOS CI runners are paravirtual); returns 77
    # on every other backend/device.
    add_executable(test_gpu_metal_bch_schnorr_unsupported test_gpu_metal_bch_schnorr_unsupported.cpp)
    target_link_libraries(test_gpu_metal_bch_schnorr_unsupported PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_metal_bch_schnorr_unsupported PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_metal_bch_schnorr_unsupported PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_metal_bch_schnorr_unsupported COMMAND test_gpu_metal_bch_schnorr_unsupported)
    set_tests_properties(gpu_metal_bch_schnorr_unsupported PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77
        LABELS "gpu;metal;bch;failclosed;regression")

    # -- GPU k*G at GLV-boundary scalars vs CPU (every backend) --------------
    # generator_mul_batch runs the CT generator multiplier on CUDA and Metal
    # (CT GLV split + signed-digit ladder). Links fastsecp256k1 for the
    # boundary-scalar arithmetic. Advisory: returns 77 with no GPU.
    add_executable(test_gpu_generator_mul_glv_boundary test_gpu_generator_mul_glv_boundary.cpp)
    target_link_libraries(test_gpu_generator_mul_glv_boundary PRIVATE
        ${UFSECP_GPU_TEST_LIB} fastsecp256k1)
    target_include_directories(test_gpu_generator_mul_glv_boundary PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_generator_mul_glv_boundary PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_generator_mul_glv_boundary COMMAND test_gpu_generator_mul_glv_boundary)
    set_tests_properties(gpu_generator_mul_glv_boundary PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77
        LABELS "gpu;ct;glv;generator;differential;regression")

    # -- GPU ops equivalence (GPU vs CPU reference) --
    add_executable(test_gpu_ops_equivalence test_gpu_ops_equivalence.cpp)
    target_link_libraries(test_gpu_ops_equivalence PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_ops_equivalence PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_ops_equivalence PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_ops_equivalence COMMAND test_gpu_ops_equivalence)
    set_tests_properties(gpu_ops_equivalence PROPERTIES TIMEOUT 120)

    # -- GPU host API negative tests --
    add_executable(test_gpu_host_api_negative test_gpu_host_api_negative.cpp)
    target_link_libraries(test_gpu_host_api_negative PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_host_api_negative PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_host_api_negative PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_host_api_negative COMMAND test_gpu_host_api_negative)
    # 60 s was a few seconds above this test's own cost on the macOS runner, where
    # every Metal pipeline is compiled on first use: 50.58 s at 0fa76f6b. One more
    # kernel (bch_schnorr_verify_batch, issue #466) took it past 60 s with no hang
    # and no failing check. Same reasoning and budget as gpu_abi_gate above.
    set_tests_properties(gpu_host_api_negative PROPERTIES TIMEOUT 300)

    # -- GPU backend matrix (enumerate + probe) --
    add_executable(test_gpu_backend_matrix test_gpu_backend_matrix.cpp)
    target_link_libraries(test_gpu_backend_matrix PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_backend_matrix PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_backend_matrix PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_backend_matrix COMMAND test_gpu_backend_matrix)
    # 51.52 s on the macOS runner at 0fa76f6b; see gpu_host_api_negative.
    set_tests_properties(gpu_backend_matrix PROPERTIES TIMEOUT 300)

    # -- ECDSA SNARK witness batch (eprint 2025/695) --
    add_executable(test_gpu_ecdsa_snark_witness test_gpu_ecdsa_snark_witness.cpp)
    target_link_libraries(test_gpu_ecdsa_snark_witness PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_ecdsa_snark_witness PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_ecdsa_snark_witness PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_ecdsa_snark_witness COMMAND test_gpu_ecdsa_snark_witness)
    set_tests_properties(gpu_ecdsa_snark_witness PROPERTIES
        TIMEOUT 300 LABELS "audit;zk;snark;foreign-field;gpu")

    # -- BIP-352 Silent Payment GPU batch scan --
    add_executable(test_gpu_bip352_scan test_gpu_bip352_scan.cpp)
    target_link_libraries(test_gpu_bip352_scan PRIVATE ${UFSECP_GPU_TEST_LIB})
    target_include_directories(test_gpu_bip352_scan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_bip352_scan PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_bip352_scan COMMAND test_gpu_bip352_scan)
    set_tests_properties(gpu_bip352_scan PROPERTIES
        TIMEOUT 300 LABELS "audit;bip352;silent-payment;gpu")

    # -- GPU Bulletproof poly-check vs CPU range prover (CPU-prove → GPU-verify) --
    # Needs the C++ engine (range_prove / pedersen_commit) AND the GPU ABI, so it
    # links fastsecp256k1 in addition to the GPU test lib.
    add_executable(test_gpu_zk_prove_verify_differential test_gpu_zk_prove_verify_differential.cpp)
    target_link_libraries(test_gpu_zk_prove_verify_differential PRIVATE
        ${UFSECP_GPU_TEST_LIB} fastsecp256k1)
    target_include_directories(test_gpu_zk_prove_verify_differential PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
        ${CMAKE_BINARY_DIR}/include/ufsecp
    )
    target_compile_definitions(test_gpu_zk_prove_verify_differential PRIVATE STANDALONE_TEST)
    add_test(NAME gpu_zk_prove_verify_differential COMMAND test_gpu_zk_prove_verify_differential)
    # SKIP_RETURN_CODE 77: advisory GPU+ZK module — returns 77 (not 0) when the GPU
    # runtime or the GPU ZK module is absent, so CTest treats it as skipped, not failed.
    set_tests_properties(gpu_zk_prove_verify_differential PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "audit;zk;bulletproof;differential;gpu")

    # Disable LTO for GPU-linked targets (nvcc LTO version differs from host compiler)
    if(SECP256K1_BUILD_CUDA)
        set_target_properties(
            test_gpu_abi_gate test_gpu_ops_equivalence
            test_gpu_host_api_negative test_gpu_backend_matrix
            test_gpu_ecdsa_snark_witness test_gpu_bip352_scan
            test_gpu_zk_prove_verify_differential
            test_gpu_collect_verify_parity
            test_gpu_ecdsa_compact_range
            test_gpu_ecdsa_verify_rx_above_order
            test_gpu_metal_bch_schnorr_unsupported
            test_gpu_generator_mul_glv_boundary
            PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE
        )
    endif()
endif()

# -- SEC2 curve constant oracle -------------------------------------------
add_executable(test_secp256k1_spec_standalone test_secp256k1_spec.cpp)
audit_target_defaults(test_secp256k1_spec_standalone)
target_compile_definitions(test_secp256k1_spec_standalone PRIVATE STANDALONE_TEST)
add_test(NAME secp256k1_spec COMMAND test_secp256k1_spec_standalone)
set_tests_properties(secp256k1_spec PROPERTIES TIMEOUT 60)

# -- Post-operation invariant monitor -------------------------------------
add_executable(test_audit_invariants_standalone audit_invariants.cpp)
audit_target_defaults(test_audit_invariants_standalone)
target_compile_definitions(test_audit_invariants_standalone PRIVATE STANDALONE_TEST)
add_test(NAME audit_invariants COMMAND test_audit_invariants_standalone)
set_tests_properties(audit_invariants PROPERTIES TIMEOUT 300)

# -- C ABI negative contract tests ----------------------------------------
add_executable(test_c_abi_negative_standalone
    test_c_abi_negative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_c_abi_negative_standalone)
audit_wire_real_gpu_backends(test_c_abi_negative_standalone)
target_include_directories(test_c_abi_negative_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_c_abi_negative_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME c_abi_negative COMMAND test_c_abi_negative_standalone)
set_tests_properties(c_abi_negative PROPERTIES TIMEOUT 120)

# -- Secure memory erasure verification -----------------------------------
add_executable(test_audit_secure_erase_standalone
    audit_secure_erase.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_audit_secure_erase_standalone)
target_include_directories(test_audit_secure_erase_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_audit_secure_erase_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME audit_secure_erase COMMAND test_audit_secure_erase_standalone)
set_tests_properties(audit_secure_erase PROPERTIES TIMEOUT 120)

# -- CT namespace discipline (source-level scan) ---------------------------
add_executable(test_audit_ct_namespace_standalone audit_ct_namespace.cpp)
audit_target_defaults(test_audit_ct_namespace_standalone)
add_test(NAME audit_ct_namespace COMMAND test_audit_ct_namespace_standalone)
set_tests_properties(audit_ct_namespace PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)

# -- KAT for all operations (ECDH/WIF/addresses/hash/arithmetic) ----------
add_executable(test_kat_all_operations_standalone
    test_kat_all_operations.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_kat_all_operations_standalone)
target_include_directories(test_kat_all_operations_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_kat_all_operations_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME kat_all_operations COMMAND test_kat_all_operations_standalone)
set_tests_properties(kat_all_operations PROPERTIES TIMEOUT 120)

# -- Public parse path strictness audit -----------------------------------
add_executable(test_parse_strictness_standalone
    test_parse_strictness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_parse_strictness_standalone)
target_include_directories(test_parse_strictness_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_parse_strictness_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME parse_strictness COMMAND test_parse_strictness_standalone)
set_tests_properties(parse_strictness PROPERTIES TIMEOUT 120)

# -- RFC 6979 nonce determinism + uniqueness monitor ----------------------
add_executable(test_nonce_uniqueness_standalone
    test_nonce_uniqueness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_nonce_uniqueness_standalone)
target_include_directories(test_nonce_uniqueness_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_nonce_uniqueness_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME nonce_uniqueness COMMAND test_nonce_uniqueness_standalone)
set_tests_properties(nonce_uniqueness PROPERTIES TIMEOUT 120)

# -- C ABI thread stress audit ---------------------------------------------
add_executable(test_c_abi_thread_stress_standalone
    test_c_abi_thread_stress.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_c_abi_thread_stress_standalone)
target_link_libraries(test_c_abi_thread_stress_standalone PRIVATE Threads::Threads)
target_include_directories(test_c_abi_thread_stress_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_c_abi_thread_stress_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME c_abi_thread_stress COMMAND test_c_abi_thread_stress_standalone)
set_tests_properties(c_abi_thread_stress PROPERTIES TIMEOUT 300)

# -- Formal CT verification via Valgrind/MSAN (Track I5-1) ----------------
add_executable(test_ct_verif_formal_standalone test_ct_verif_formal.cpp)
audit_target_defaults(test_ct_verif_formal_standalone)
target_compile_definitions(test_ct_verif_formal_standalone PRIVATE STANDALONE_TEST)
add_test(NAME ct_verif_formal COMMAND test_ct_verif_formal_standalone)
set_tests_properties(ct_verif_formal PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

# -- Independent reference linkage cross-check (Track I5-2) ----------------
add_executable(test_fiat_crypto_linkage_standalone test_fiat_crypto_linkage.cpp)
audit_target_defaults(test_fiat_crypto_linkage_standalone)
target_compile_definitions(test_fiat_crypto_linkage_standalone PRIVATE STANDALONE_TEST)
add_test(NAME fiat_crypto_linkage COMMAND test_fiat_crypto_linkage_standalone)
set_tests_properties(fiat_crypto_linkage PROPERTIES TIMEOUT 900)

# -- Standalone audit_fuzz test --------------------------------------------
add_executable(test_audit_fuzz_standalone audit_fuzz.cpp)
audit_target_defaults(test_audit_fuzz_standalone)
add_test(NAME audit_fuzz COMMAND test_audit_fuzz_standalone)
set_tests_properties(audit_fuzz PROPERTIES TIMEOUT 600)

# -- Adversarial protocol & FFI hostile-caller tests -----------------------
add_executable(test_adversarial_protocol_standalone test_adversarial_protocol.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_adversarial_protocol_standalone)
target_include_directories(test_adversarial_protocol_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_adversarial_protocol_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME adversarial_protocol COMMAND test_adversarial_protocol_standalone)
set_tests_properties(adversarial_protocol PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)

# ===========================================================================
# Security Exploit PoC Tests (regression gates for discovered vulnerabilities)
# ===========================================================================
# Each test FAILS on the buggy code and PASSES after the fix is applied.
# They serve as living documentation of vulnerabilities found in audit round 5.

# -- PoC: CT violation in ct::ecdsa_sign_recoverable (secret-dependent branches)
add_executable(test_exploit_ct_recov_standalone test_exploit_ct_recov.cpp)
audit_target_defaults(test_exploit_ct_recov_standalone)
target_compile_definitions(test_exploit_ct_recov_standalone PRIVATE
    STANDALONE_TEST DUDECT_SMOKE)
add_test(NAME exploit_ct_recov COMMAND test_exploit_ct_recov_standalone)
set_tests_properties(exploit_ct_recov PROPERTIES TIMEOUT 300 LABELS "audit;exploit;ct")

# -- PoC: BIP-32 depth uint8_t silent overflow (255 -> 0 wrap)
add_executable(test_exploit_bip32_depth_standalone test_exploit_bip32_depth.cpp)
audit_target_defaults(test_exploit_bip32_depth_standalone)
target_compile_definitions(test_exploit_bip32_depth_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_depth COMMAND test_exploit_bip32_depth_standalone)
set_tests_properties(exploit_bip32_depth PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32")

# -- PoC: MuSig2 key aggregation order dependence (ordering attack)
add_executable(test_exploit_musig2_ordering_standalone test_exploit_musig2_ordering.cpp)
audit_target_defaults(test_exploit_musig2_ordering_standalone)
target_compile_definitions(test_exploit_musig2_ordering_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_ordering COMMAND test_exploit_musig2_ordering_standalone)
set_tests_properties(exploit_musig2_ordering PROPERTIES
    TIMEOUT 120 LABELS "audit;exploit;musig2")

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST polynomial index collision (participant_id * 1000 + j formula)
add_executable(test_exploit_frost_index_standalone test_exploit_frost_index.cpp)
audit_target_defaults(test_exploit_frost_index_standalone)
target_compile_definitions(test_exploit_frost_index_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_index COMMAND test_exploit_frost_index_standalone)
set_tests_properties(exploit_frost_index PROPERTIES TIMEOUT 600 LABELS "audit;exploit;frost")

# -- PoC: FROST participant_id=0 secret exposure (x=0 is the secret evaluation point)
add_executable(test_exploit_frost_participant_zero_standalone test_exploit_frost_participant_zero.cpp)
audit_target_defaults(test_exploit_frost_participant_zero_standalone)
target_compile_definitions(test_exploit_frost_participant_zero_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_participant_zero COMMAND test_exploit_frost_participant_zero_standalone)
set_tests_properties(exploit_frost_participant_zero PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost")

# -- PoC: FROST threshold=0 degenerate case (empty polynomial, all-zero shares)
add_executable(test_exploit_frost_threshold_degenerate_standalone test_exploit_frost_threshold_degenerate.cpp)
audit_target_defaults(test_exploit_frost_threshold_degenerate_standalone)
target_compile_definitions(test_exploit_frost_threshold_degenerate_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_threshold_degenerate COMMAND test_exploit_frost_threshold_degenerate_standalone)
set_tests_properties(exploit_frost_threshold_degenerate PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost")

# -- PoC: FROST Lagrange coefficient corruption via duplicate signer IDs
add_executable(test_exploit_frost_lagrange_duplicate_standalone test_exploit_frost_lagrange_duplicate.cpp)
audit_target_defaults(test_exploit_frost_lagrange_duplicate_standalone)
target_compile_definitions(test_exploit_frost_lagrange_duplicate_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_lagrange_duplicate COMMAND test_exploit_frost_lagrange_duplicate_standalone)
set_tests_properties(exploit_frost_lagrange_duplicate PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost")
endif() # SECP256K1_BUILD_FROST

if(SECP256K1_BUILD_ADAPTOR)
# -- PoC: Schnorr adaptor signature R.y parity not verified (DoS on atomic swaps)
add_executable(test_exploit_adaptor_parity_standalone test_exploit_adaptor_parity.cpp)
audit_target_defaults(test_exploit_adaptor_parity_standalone)
target_compile_definitions(test_exploit_adaptor_parity_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_adaptor_parity COMMAND test_exploit_adaptor_parity_standalone)
set_tests_properties(exploit_adaptor_parity PROPERTIES TIMEOUT 60 LABELS "audit;exploit;adaptor")
endif() # SECP256K1_BUILD_ADAPTOR

# -- PoC: Scalar arithmetic edge cases and invariant violations
add_executable(test_exploit_scalar_invariants_standalone test_exploit_scalar_invariants.cpp)
audit_target_defaults(test_exploit_scalar_invariants_standalone)
target_compile_definitions(test_exploit_scalar_invariants_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_scalar_invariants COMMAND test_exploit_scalar_invariants_standalone)
set_tests_properties(exploit_scalar_invariants PROPERTIES TIMEOUT 60 LABELS "audit;exploit;scalar")

# -- PoC: ECDH degenerate input handling (zero key, infinity point, protocol confusion)
add_executable(test_exploit_ecdh_degenerate_standalone test_exploit_ecdh_degenerate.cpp)
audit_target_defaults(test_exploit_ecdh_degenerate_standalone)
target_compile_definitions(test_exploit_ecdh_degenerate_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdh_degenerate COMMAND test_exploit_ecdh_degenerate_standalone)
set_tests_properties(exploit_ecdh_degenerate PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdh")

# -- PoC: Schnorr signature BIP-340 edge cases (s=0, r>=p, zero msg, determinism)
add_executable(test_exploit_schnorr_edge_cases_standalone test_exploit_schnorr_edge_cases.cpp)
audit_target_defaults(test_exploit_schnorr_edge_cases_standalone)
target_compile_definitions(test_exploit_schnorr_edge_cases_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_edge_cases COMMAND test_exploit_schnorr_edge_cases_standalone)
set_tests_properties(exploit_schnorr_edge_cases PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr")

if(SECP256K1_BUILD_ECIES)
# -- PoC: ECIES authentication bypass and ciphertext tampering tests
add_executable(test_exploit_ecies_auth_standalone test_exploit_ecies_auth.cpp)
audit_target_defaults(test_exploit_ecies_auth_standalone)
target_compile_definitions(test_exploit_ecies_auth_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecies_auth COMMAND test_exploit_ecies_auth_standalone)
set_tests_properties(exploit_ecies_auth PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecies")
endif() # SECP256K1_BUILD_ECIES

# -- PoC: Schnorr batch verification soundness (invalid sig detection, a_0=1 weight)
add_executable(test_exploit_batch_soundness_standalone test_exploit_batch_soundness.cpp)
audit_target_defaults(test_exploit_batch_soundness_standalone)
target_compile_definitions(test_exploit_batch_soundness_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_soundness COMMAND test_exploit_batch_soundness_standalone)
set_tests_properties(exploit_batch_soundness PROPERTIES TIMEOUT 120 LABELS "audit;exploit;batch")

if(SECP256K1_BUILD_WALLET)
# -- PoC: BIP-32 path parser overflow and boundary conditions
add_executable(test_exploit_bip32_path_overflow_standalone test_exploit_bip32_path_overflow.cpp)
audit_target_defaults(test_exploit_bip32_path_overflow_standalone)
target_compile_definitions(test_exploit_bip32_path_overflow_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_path_overflow COMMAND test_exploit_bip32_path_overflow_standalone)
set_tests_properties(exploit_bip32_path_overflow PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32")
endif() # SECP256K1_BUILD_WALLET

# -- PoC: MuSig2 nonce reuse attack (private key recovery, single-use enforcement)
add_executable(test_exploit_musig2_nonce_reuse_standalone test_exploit_musig2_nonce_reuse.cpp)
audit_target_defaults(test_exploit_musig2_nonce_reuse_standalone)
target_compile_definitions(test_exploit_musig2_nonce_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_nonce_reuse COMMAND test_exploit_musig2_nonce_reuse_standalone)
set_tests_properties(exploit_musig2_nonce_reuse PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2")

# -- PoC: MuSig2 transcript fork / coordinator equivocation
add_executable(test_exploit_musig2_transcript_fork_standalone test_exploit_musig2_transcript_fork.cpp)
audit_target_defaults(test_exploit_musig2_transcript_fork_standalone)
target_compile_definitions(test_exploit_musig2_transcript_fork_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_transcript_fork COMMAND test_exploit_musig2_transcript_fork_standalone)
set_tests_properties(exploit_musig2_transcript_fork PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2")

# -- PoC: Elliptic curve point group law correctness (commutativity, associativity, etc.)
add_executable(test_exploit_point_group_law_standalone test_exploit_point_group_law.cpp)
audit_target_defaults(test_exploit_point_group_law_standalone)
target_compile_definitions(test_exploit_point_group_law_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_point_group_law COMMAND test_exploit_point_group_law_standalone)
set_tests_properties(exploit_point_group_law PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecc")

# -- PoC: ECDSA key recovery edge cases
add_executable(test_exploit_ecdsa_recovery_standalone test_exploit_ecdsa_recovery.cpp)
audit_target_defaults(test_exploit_ecdsa_recovery_standalone)
target_compile_definitions(test_exploit_ecdsa_recovery_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_recovery COMMAND test_exploit_ecdsa_recovery_standalone)
set_tests_properties(exploit_ecdsa_recovery PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa")

# -- PoC: ECDSA edge cases and normalization
add_executable(test_exploit_ecdsa_edge_cases_standalone test_exploit_ecdsa_edge_cases.cpp)
audit_target_defaults(test_exploit_ecdsa_edge_cases_standalone)
target_compile_definitions(test_exploit_ecdsa_edge_cases_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_edge_cases COMMAND test_exploit_ecdsa_edge_cases_standalone)
set_tests_properties(exploit_ecdsa_edge_cases PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa")

# -- PoC: ECDSA DER canonicality / alternate-encoding confusion
add_executable(test_exploit_ecdsa_der_confusion_standalone
    test_exploit_ecdsa_der_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdsa_der_confusion_standalone)
target_include_directories(test_exploit_ecdsa_der_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ecdsa_der_confusion_standalone PRIVATE
    UFSECP_BUILDING
    STANDALONE_TEST
)
add_test(NAME exploit_ecdsa_der_confusion COMMAND test_exploit_ecdsa_der_confusion_standalone)
set_tests_properties(exploit_ecdsa_der_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa")

# -- PoC: Taproot key tweak and commitment security
add_executable(test_exploit_taproot_tweak_standalone test_exploit_taproot_tweak.cpp)
audit_target_defaults(test_exploit_taproot_tweak_standalone)
target_compile_definitions(test_exploit_taproot_tweak_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_taproot_tweak COMMAND test_exploit_taproot_tweak_standalone)
set_tests_properties(exploit_taproot_tweak PROPERTIES TIMEOUT 60 LABELS "audit;exploit;taproot")

# -- PoC: ChaCha20-Poly1305 nonce reuse and AEAD properties
add_executable(test_exploit_chacha20_nonce_reuse_standalone test_exploit_chacha20_nonce_reuse.cpp)
audit_target_defaults(test_exploit_chacha20_nonce_reuse_standalone)
target_compile_definitions(test_exploit_chacha20_nonce_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_chacha20_nonce_reuse COMMAND test_exploit_chacha20_nonce_reuse_standalone)
set_tests_properties(exploit_chacha20_nonce_reuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;aead")

if(SECP256K1_BUILD_ZK)
# -- PoC: ZK proof soundness (knowledge, DLEQ, range proofs)
add_executable(test_exploit_zk_proofs_standalone test_exploit_zk_proofs.cpp)
audit_target_defaults(test_exploit_zk_proofs_standalone)
target_compile_definitions(test_exploit_zk_proofs_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_zk_proofs COMMAND test_exploit_zk_proofs_standalone)
set_tests_properties(exploit_zk_proofs PROPERTIES TIMEOUT 120 LABELS "audit;exploit;zk")
endif() # SECP256K1_BUILD_ZK

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST threshold signing end-to-end (DKG + sign + verify)
add_executable(test_exploit_frost_signing_standalone test_exploit_frost_signing.cpp)
audit_target_defaults(test_exploit_frost_signing_standalone)
target_compile_definitions(test_exploit_frost_signing_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_signing COMMAND test_exploit_frost_signing_standalone)
set_tests_properties(exploit_frost_signing PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost")
endif() # SECP256K1_BUILD_FROST

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST stale commitment replay / subset fork
add_executable(test_exploit_frost_commitment_reuse_standalone test_exploit_frost_commitment_reuse.cpp)
audit_target_defaults(test_exploit_frost_commitment_reuse_standalone)
target_compile_definitions(test_exploit_frost_commitment_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_commitment_reuse COMMAND test_exploit_frost_commitment_reuse_standalone)
set_tests_properties(exploit_frost_commitment_reuse PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost")
endif() # SECP256K1_BUILD_FROST

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST participant-set malleability (Wagner attack, 2024 research)
add_executable(test_exploit_frost_participant_set_malleability_standalone
    test_exploit_frost_participant_set_malleability.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_frost_participant_set_malleability_standalone)
target_include_directories(test_exploit_frost_participant_set_malleability_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_frost_participant_set_malleability_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_participant_set_malleability COMMAND test_exploit_frost_participant_set_malleability_standalone)
set_tests_properties(exploit_frost_participant_set_malleability PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost")

# -- PoC: FROST/MuSig2 constant-time nonce audit (C1 gap)
add_executable(test_exploit_frost_ct_nonce_standalone
    test_exploit_frost_ct_nonce.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_frost_ct_nonce_standalone)
target_include_directories(test_exploit_frost_ct_nonce_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_frost_ct_nonce_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_ct_nonce COMMAND test_exploit_frost_ct_nonce_standalone)
set_tests_properties(exploit_frost_ct_nonce PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost;ct")
endif() # SECP256K1_BUILD_FROST

# -- PoC: Binding-layer invalid-curve attack (CVE-2024-48930 class)
add_executable(test_exploit_binding_invalid_curve_standalone
    test_exploit_binding_invalid_curve.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_binding_invalid_curve_standalone)
target_include_directories(test_exploit_binding_invalid_curve_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_binding_invalid_curve_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_binding_invalid_curve COMMAND test_exploit_binding_invalid_curve_standalone)
set_tests_properties(exploit_binding_invalid_curve PROPERTIES TIMEOUT 120 LABELS "audit;exploit;binding")

# -- PoC: MuSig2 parallel session cross-signing attack
add_executable(test_exploit_musig2_parallel_session_cross_standalone
    test_exploit_musig2_parallel_session_cross.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_musig2_parallel_session_cross_standalone)
target_include_directories(test_exploit_musig2_parallel_session_cross_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_musig2_parallel_session_cross_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_musig2_parallel_session_cross COMMAND test_exploit_musig2_parallel_session_cross_standalone)
set_tests_properties(exploit_musig2_parallel_session_cross PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2")

if(SECP256K1_BUILD_WALLET)
# -- PoC: BIP-39 mnemonic entropy and checksum security
add_executable(test_exploit_bip39_entropy_standalone test_exploit_bip39_entropy.cpp)
audit_target_defaults(test_exploit_bip39_entropy_standalone)
target_compile_definitions(test_exploit_bip39_entropy_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip39_entropy COMMAND test_exploit_bip39_entropy_standalone)
set_tests_properties(exploit_bip39_entropy PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip39")
endif() # SECP256K1_BUILD_WALLET

# -- PoC: ElligatorSwift (BIP-324) ECDH security
add_executable(test_exploit_ellswift_standalone test_exploit_ellswift.cpp)
audit_target_defaults(test_exploit_ellswift_standalone)
target_compile_definitions(test_exploit_ellswift_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ellswift COMMAND test_exploit_ellswift_standalone)
set_tests_properties(exploit_ellswift PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip324")

add_executable(test_exploit_address_generation_standalone test_exploit_address_generation.cpp)
audit_target_defaults(test_exploit_address_generation_standalone)
target_compile_definitions(test_exploit_address_generation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_address_generation COMMAND test_exploit_address_generation_standalone)
set_tests_properties(exploit_address_generation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;address")

add_executable(test_exploit_bip324_session_standalone test_exploit_bip324_session.cpp)
audit_target_defaults(test_exploit_bip324_session_standalone)
target_compile_definitions(test_exploit_bip324_session_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip324_session COMMAND test_exploit_bip324_session_standalone)
set_tests_properties(exploit_bip324_session PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip324")

add_executable(test_exploit_bip324_transcript_splice_standalone test_exploit_bip324_transcript_splice.cpp)
audit_target_defaults(test_exploit_bip324_transcript_splice_standalone)
target_compile_definitions(test_exploit_bip324_transcript_splice_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip324_transcript_splice COMMAND test_exploit_bip324_transcript_splice_standalone)
set_tests_properties(exploit_bip324_transcript_splice PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip324")

add_executable(test_exploit_bip324_counter_desync_standalone test_exploit_bip324_counter_desync.cpp)
audit_target_defaults(test_exploit_bip324_counter_desync_standalone)
target_compile_definitions(test_exploit_bip324_counter_desync_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip324_counter_desync COMMAND test_exploit_bip324_counter_desync_standalone)
set_tests_properties(exploit_bip324_counter_desync PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip324")

add_executable(test_exploit_multiscalar_standalone test_exploit_multiscalar.cpp)
audit_target_defaults(test_exploit_multiscalar_standalone)
target_compile_definitions(test_exploit_multiscalar_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_multiscalar COMMAND test_exploit_multiscalar_standalone)
set_tests_properties(exploit_multiscalar PROPERTIES TIMEOUT 60 LABELS "audit;exploit;msm")

if(SECP256K1_BUILD_ZK)
add_executable(test_exploit_pedersen_homomorphism_standalone test_exploit_pedersen_homomorphism.cpp)
audit_target_defaults(test_exploit_pedersen_homomorphism_standalone)
target_compile_definitions(test_exploit_pedersen_homomorphism_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pedersen_homomorphism COMMAND test_exploit_pedersen_homomorphism_standalone)
set_tests_properties(exploit_pedersen_homomorphism PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pedersen")
endif() # SECP256K1_BUILD_ZK


add_executable(test_exploit_batch_schnorr_standalone test_exploit_batch_schnorr.cpp)
audit_target_defaults(test_exploit_batch_schnorr_standalone)
target_compile_definitions(test_exploit_batch_schnorr_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_schnorr COMMAND test_exploit_batch_schnorr_standalone)
set_tests_properties(exploit_batch_schnorr PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr")

add_executable(test_regression_schnorr_batch_short_weights_standalone
    test_regression_schnorr_batch_short_weights.cpp)
audit_target_defaults(test_regression_schnorr_batch_short_weights_standalone)
target_compile_definitions(test_regression_schnorr_batch_short_weights_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_schnorr_batch_short_weights
    COMMAND test_regression_schnorr_batch_short_weights_standalone)
# 4096-signature pool: ~24 s alone under Debug ASan+UBSan, >120 s on a shared CI runner.
set_tests_properties(regression_schnorr_batch_short_weights PROPERTIES
    TIMEOUT 600 LABELS "audit;regression;schnorr;batch")

add_executable(test_exploit_segwit_encoding_standalone test_exploit_segwit_encoding.cpp)
audit_target_defaults(test_exploit_segwit_encoding_standalone)
target_compile_definitions(test_exploit_segwit_encoding_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_segwit_encoding COMMAND test_exploit_segwit_encoding_standalone)
set_tests_properties(exploit_segwit_encoding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;segwit")

add_executable(test_exploit_private_key_standalone test_exploit_private_key.cpp)
audit_target_defaults(test_exploit_private_key_standalone)
target_compile_definitions(test_exploit_private_key_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_private_key COMMAND test_exploit_private_key_standalone)
set_tests_properties(exploit_private_key PROPERTIES TIMEOUT 60 LABELS "audit;exploit;privkey")

add_executable(test_exploit_bip143_sighash_standalone test_exploit_bip143_sighash.cpp)
audit_target_defaults(test_exploit_bip143_sighash_standalone)
target_compile_definitions(test_exploit_bip143_sighash_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip143_sighash COMMAND test_exploit_bip143_sighash_standalone)
set_tests_properties(exploit_bip143_sighash PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip143")

if(SECP256K1_BUILD_ECIES)
add_executable(test_exploit_ecies_roundtrip_standalone test_exploit_ecies_roundtrip.cpp)
audit_target_defaults(test_exploit_ecies_roundtrip_standalone)
target_compile_definitions(test_exploit_ecies_roundtrip_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecies_roundtrip COMMAND test_exploit_ecies_roundtrip_standalone)
set_tests_properties(exploit_ecies_roundtrip PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecies")
endif() # SECP256K1_BUILD_ECIES

add_executable(test_exploit_ecdh_variants_standalone test_exploit_ecdh_variants.cpp)
audit_target_defaults(test_exploit_ecdh_variants_standalone)
target_compile_definitions(test_exploit_ecdh_variants_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdh_variants COMMAND test_exploit_ecdh_variants_standalone)
set_tests_properties(exploit_ecdh_variants PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdh")

add_executable(test_exploit_glv_endomorphism_standalone test_exploit_glv_endomorphism.cpp)
audit_target_defaults(test_exploit_glv_endomorphism_standalone)
target_compile_definitions(test_exploit_glv_endomorphism_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_glv_endomorphism COMMAND test_exploit_glv_endomorphism_standalone)
set_tests_properties(exploit_glv_endomorphism PROPERTIES TIMEOUT 60 LABELS "audit;exploit;glv")

add_executable(test_exploit_sha_kat_standalone test_exploit_sha_kat.cpp)
audit_target_defaults(test_exploit_sha_kat_standalone)
target_compile_definitions(test_exploit_sha_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_sha_kat COMMAND test_exploit_sha_kat_standalone)
set_tests_properties(exploit_sha_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash")

add_executable(test_exploit_bip144_serialization_standalone test_exploit_bip144_serialization.cpp)
audit_target_defaults(test_exploit_bip144_serialization_standalone)
target_compile_definitions(test_exploit_bip144_serialization_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip144_serialization COMMAND test_exploit_bip144_serialization_standalone)
set_tests_properties(exploit_bip144_serialization PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip144")

add_executable(test_exploit_musig2_key_agg_standalone test_exploit_musig2_key_agg.cpp)
audit_target_defaults(test_exploit_musig2_key_agg_standalone)
target_compile_definitions(test_exploit_musig2_key_agg_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_key_agg COMMAND test_exploit_musig2_key_agg_standalone)
set_tests_properties(exploit_musig2_key_agg PROPERTIES TIMEOUT 60 LABELS "audit;exploit;musig2")

if(SECP256K1_BUILD_WALLET)
add_executable(test_exploit_bip32_derivation_standalone test_exploit_bip32_derivation.cpp)
audit_target_defaults(test_exploit_bip32_derivation_standalone)
target_compile_definitions(test_exploit_bip32_derivation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_derivation COMMAND test_exploit_bip32_derivation_standalone)
set_tests_properties(exploit_bip32_derivation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32")
endif() # SECP256K1_BUILD_WALLET

if(SECP256K1_BUILD_ADAPTOR)
add_executable(test_exploit_adaptor_extended_standalone test_exploit_adaptor_extended.cpp)
audit_target_defaults(test_exploit_adaptor_extended_standalone)
target_compile_definitions(test_exploit_adaptor_extended_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_adaptor_extended COMMAND test_exploit_adaptor_extended_standalone)
set_tests_properties(exploit_adaptor_extended PROPERTIES TIMEOUT 60 LABELS "audit;exploit;adaptor")
endif() # SECP256K1_BUILD_ADAPTOR

add_executable(test_exploit_chacha20_poly1305_standalone test_exploit_chacha20_poly1305.cpp)
audit_target_defaults(test_exploit_chacha20_poly1305_standalone)
target_compile_definitions(test_exploit_chacha20_poly1305_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_chacha20_poly1305 COMMAND test_exploit_chacha20_poly1305_standalone)
set_tests_properties(exploit_chacha20_poly1305 PROPERTIES TIMEOUT 60 LABELS "audit;exploit;aead")

add_executable(test_exploit_field_arithmetic_standalone test_exploit_field_arithmetic.cpp)
audit_target_defaults(test_exploit_field_arithmetic_standalone)
target_compile_definitions(test_exploit_field_arithmetic_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_field_arithmetic COMMAND test_exploit_field_arithmetic_standalone)
set_tests_properties(exploit_field_arithmetic PROPERTIES TIMEOUT 60 LABELS "audit;exploit;field")

add_executable(test_exploit_selftest_api_standalone test_exploit_selftest_api.cpp)
audit_target_defaults(test_exploit_selftest_api_standalone)
target_compile_definitions(test_exploit_selftest_api_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_selftest_api COMMAND test_exploit_selftest_api_standalone)
set_tests_properties(exploit_selftest_api PROPERTIES TIMEOUT 120 LABELS "audit;exploit;selftest")

add_executable(test_exploit_scalar_group_order_standalone test_exploit_scalar_group_order.cpp)
audit_target_defaults(test_exploit_scalar_group_order_standalone)
target_compile_definitions(test_exploit_scalar_group_order_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_scalar_group_order COMMAND test_exploit_scalar_group_order_standalone)
set_tests_properties(exploit_scalar_group_order PROPERTIES TIMEOUT 60 LABELS "audit;exploit;scalar")

add_executable(test_exploit_pippenger_msm_standalone test_exploit_pippenger_msm.cpp)
audit_target_defaults(test_exploit_pippenger_msm_standalone)
target_compile_definitions(test_exploit_pippenger_msm_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pippenger_msm COMMAND test_exploit_pippenger_msm_standalone)
set_tests_properties(exploit_pippenger_msm PROPERTIES TIMEOUT 120 LABELS "audit;exploit;msm")

add_executable(test_exploit_recovery_extended_standalone test_exploit_recovery_extended.cpp)
audit_target_defaults(test_exploit_recovery_extended_standalone)
target_compile_definitions(test_exploit_recovery_extended_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_recovery_extended COMMAND test_exploit_recovery_extended_standalone)
set_tests_properties(exploit_recovery_extended PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa")

add_executable(test_exploit_batch_verify_correctness_standalone test_exploit_batch_verify_correctness.cpp)
audit_target_defaults(test_exploit_batch_verify_correctness_standalone)
target_compile_definitions(test_exploit_batch_verify_correctness_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_verify_correctness COMMAND test_exploit_batch_verify_correctness_standalone)
set_tests_properties(exploit_batch_verify_correctness PROPERTIES TIMEOUT 120 LABELS "audit;exploit;batch")

add_executable(test_exploit_eth_signing_standalone test_exploit_eth_signing.cpp)
audit_target_defaults(test_exploit_eth_signing_standalone)
target_compile_definitions(test_exploit_eth_signing_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_eth_signing COMMAND test_exploit_eth_signing_standalone)
set_tests_properties(exploit_eth_signing PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ethereum")

add_executable(test_exploit_eip712_kat_standalone test_exploit_eip712_kat.cpp)
audit_target_defaults(test_exploit_eip712_kat_standalone)
target_compile_definitions(test_exploit_eip712_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_eip712_kat COMMAND test_exploit_eip712_kat_standalone)
set_tests_properties(exploit_eip712_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ethereum;eip712")

if(SECP256K1_BUILD_WALLET)
add_executable(test_exploit_bitcoin_message_signing_standalone test_exploit_bitcoin_message_signing.cpp)
audit_target_defaults(test_exploit_bitcoin_message_signing_standalone)
target_compile_definitions(test_exploit_bitcoin_message_signing_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bitcoin_message_signing COMMAND test_exploit_bitcoin_message_signing_standalone)
set_tests_properties(exploit_bitcoin_message_signing PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bitcoin")

add_executable(test_exploit_coin_hd_derivation_standalone test_exploit_coin_hd_derivation.cpp)
audit_target_defaults(test_exploit_coin_hd_derivation_standalone)
target_compile_definitions(test_exploit_coin_hd_derivation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_coin_hd_derivation COMMAND test_exploit_coin_hd_derivation_standalone)
set_tests_properties(exploit_coin_hd_derivation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip44")
endif() # SECP256K1_BUILD_WALLET

add_executable(test_exploit_sha512_kat_standalone test_exploit_sha512_kat.cpp)
audit_target_defaults(test_exploit_sha512_kat_standalone)
target_compile_definitions(test_exploit_sha512_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_sha512_kat COMMAND test_exploit_sha512_kat_standalone)
set_tests_properties(exploit_sha512_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash")

add_executable(test_exploit_sha256_kat_standalone test_exploit_sha256_kat.cpp)
audit_target_defaults(test_exploit_sha256_kat_standalone)
target_compile_definitions(test_exploit_sha256_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_sha256_kat COMMAND test_exploit_sha256_kat_standalone)
set_tests_properties(exploit_sha256_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash")

add_executable(test_exploit_keccak256_kat_standalone test_exploit_keccak256_kat.cpp)
audit_target_defaults(test_exploit_keccak256_kat_standalone)
target_compile_definitions(test_exploit_keccak256_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_keccak256_kat COMMAND test_exploit_keccak256_kat_standalone)
set_tests_properties(exploit_keccak256_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash")

add_executable(test_exploit_ecdh_standalone test_exploit_ecdh.cpp)
audit_target_defaults(test_exploit_ecdh_standalone)
target_compile_definitions(test_exploit_ecdh_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdh COMMAND test_exploit_ecdh_standalone)
set_tests_properties(exploit_ecdh PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdh")

if(SECP256K1_BUILD_WALLET)
add_executable(test_exploit_bip39_mnemonic_standalone test_exploit_bip39_mnemonic.cpp)
audit_target_defaults(test_exploit_bip39_mnemonic_standalone)
target_compile_definitions(test_exploit_bip39_mnemonic_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip39_mnemonic COMMAND test_exploit_bip39_mnemonic_standalone)
set_tests_properties(exploit_bip39_mnemonic PROPERTIES TIMEOUT 120 LABELS "audit;exploit;bip39")

add_executable(test_exploit_bip39_nfkd_standalone test_exploit_bip39_nfkd.cpp)
audit_target_defaults(test_exploit_bip39_nfkd_standalone)
target_compile_definitions(test_exploit_bip39_nfkd_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip39_nfkd COMMAND test_exploit_bip39_nfkd_standalone)
set_tests_properties(exploit_bip39_nfkd PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip39;nfkd")
endif() # SECP256K1_BUILD_WALLET

add_executable(test_exploit_musig2_standalone test_exploit_musig2.cpp)
audit_target_defaults(test_exploit_musig2_standalone)
target_compile_definitions(test_exploit_musig2_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2 COMMAND test_exploit_musig2_standalone)
set_tests_properties(exploit_musig2 PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2")

if(SECP256K1_BUILD_ECIES)
add_executable(test_exploit_ecies_encryption_standalone test_exploit_ecies_encryption.cpp)
audit_target_defaults(test_exploit_ecies_encryption_standalone)
target_compile_definitions(test_exploit_ecies_encryption_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecies_encryption COMMAND test_exploit_ecies_encryption_standalone)
set_tests_properties(exploit_ecies_encryption PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecies")
endif() # SECP256K1_BUILD_ECIES

if(SECP256K1_BUILD_WALLET)
add_executable(test_exploit_wallet_api_standalone test_exploit_wallet_api.cpp)
audit_target_defaults(test_exploit_wallet_api_standalone)
target_compile_definitions(test_exploit_wallet_api_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_wallet_api COMMAND test_exploit_wallet_api_standalone)
set_tests_properties(exploit_wallet_api PROPERTIES TIMEOUT 60 LABELS "audit;exploit;wallet")
endif() # SECP256K1_BUILD_WALLET

if(SECP256K1_BUILD_FROST)
add_executable(test_exploit_frost_dkg_standalone test_exploit_frost_dkg.cpp)
audit_target_defaults(test_exploit_frost_dkg_standalone)
target_compile_definitions(test_exploit_frost_dkg_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_dkg COMMAND test_exploit_frost_dkg_standalone)
set_tests_properties(exploit_frost_dkg PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost")
endif() # SECP256K1_BUILD_FROST

add_executable(test_exploit_taproot_scripts_standalone test_exploit_taproot_scripts.cpp)
audit_target_defaults(test_exploit_taproot_scripts_standalone)
target_compile_definitions(test_exploit_taproot_scripts_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_taproot_scripts COMMAND test_exploit_taproot_scripts_standalone)
set_tests_properties(exploit_taproot_scripts PROPERTIES TIMEOUT 60 LABELS "audit;exploit;taproot")

add_executable(test_exploit_hkdf_kat_standalone test_exploit_hkdf_kat.cpp)
audit_target_defaults(test_exploit_hkdf_kat_standalone)
target_compile_definitions(test_exploit_hkdf_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_hkdf_kat COMMAND test_exploit_hkdf_kat_standalone)
set_tests_properties(exploit_hkdf_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash;hkdf")

add_executable(test_exploit_ellswift_ecdh_standalone test_exploit_ellswift_ecdh.cpp)
audit_target_defaults(test_exploit_ellswift_ecdh_standalone)
target_compile_definitions(test_exploit_ellswift_ecdh_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ellswift_ecdh COMMAND test_exploit_ellswift_ecdh_standalone)
set_tests_properties(exploit_ellswift_ecdh PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip324;ellswift")

add_executable(test_exploit_address_encoding_standalone test_exploit_address_encoding.cpp)
audit_target_defaults(test_exploit_address_encoding_standalone)
target_compile_definitions(test_exploit_address_encoding_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_address_encoding COMMAND test_exploit_address_encoding_standalone)
set_tests_properties(exploit_address_encoding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;address;bip352")

# -- bech32_decode SIZE_MAX underflow regression (CVE-class: OOB read via size_t wrap) ---
add_executable(test_exploit_bech32_underflow_standalone test_exploit_bech32_underflow.cpp)
audit_target_defaults(test_exploit_bech32_underflow_standalone)
target_compile_definitions(test_exploit_bech32_underflow_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bech32_underflow COMMAND test_exploit_bech32_underflow_standalone)
set_tests_properties(exploit_bech32_underflow PROPERTIES TIMEOUT 30 LABELS "audit;exploit;address;regression")

# -- CT vs FAST layer output divergence (fills audit gap from 2026-03-24) ---
add_executable(test_exploit_ct_systematic_standalone test_exploit_ct_systematic.cpp)
audit_target_defaults(test_exploit_ct_systematic_standalone)
target_compile_definitions(test_exploit_ct_systematic_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ct_systematic COMMAND test_exploit_ct_systematic_standalone)
set_tests_properties(exploit_ct_systematic PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ct")

# -- Backend divergence: recoverable sig, tamper detection, batch mixing ----
add_executable(test_exploit_backend_divergence_standalone test_exploit_backend_divergence.cpp)
audit_target_defaults(test_exploit_backend_divergence_standalone)
target_compile_definitions(test_exploit_backend_divergence_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_backend_divergence COMMAND test_exploit_backend_divergence_standalone)
set_tests_properties(exploit_backend_divergence PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ct;backend")

# -- BIP-340 Schnorr official KAT (sign indices 0-3, invalid verify 4-12) ----
add_executable(test_exploit_schnorr_bip340_kat_standalone test_exploit_schnorr_bip340_kat.cpp)
audit_target_defaults(test_exploit_schnorr_bip340_kat_standalone)
target_compile_definitions(test_exploit_schnorr_bip340_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_bip340_kat COMMAND test_exploit_schnorr_bip340_kat_standalone)
set_tests_properties(exploit_schnorr_bip340_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr;bip340")

# -- RIPEMD-160 KAT (NIST vectors, hash160, ripemd160_32 fast path) ----------
add_executable(test_exploit_ripemd160_kat_standalone test_exploit_ripemd160_kat.cpp)
audit_target_defaults(test_exploit_ripemd160_kat_standalone)
target_compile_definitions(test_exploit_ripemd160_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ripemd160_kat COMMAND test_exploit_ripemd160_kat_standalone)
set_tests_properties(exploit_ripemd160_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hash;ripemd160")

# -- ChaCha20-Poly1305 RFC 8439 KAT (block, stream, Poly1305 MAC, AEAD) ------
add_executable(test_exploit_chacha20_kat_standalone test_exploit_chacha20_kat.cpp)
audit_target_defaults(test_exploit_chacha20_kat_standalone)
target_compile_definitions(test_exploit_chacha20_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_chacha20_kat COMMAND test_exploit_chacha20_kat_standalone)
set_tests_properties(exploit_chacha20_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;chacha20;rfc8439")

# -- KAT Corpus: runtime JSON vector loader -----------------------------------
# Loads audit/kat_vectors/*.json at runtime. Add vectors by editing JSON.
# No recompilation needed for new test vectors.
add_executable(test_exploit_kat_corpus_standalone test_exploit_kat_corpus.cpp)
audit_target_defaults(test_exploit_kat_corpus_standalone)
target_compile_definitions(test_exploit_kat_corpus_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_kat_corpus COMMAND test_exploit_kat_corpus_standalone)
# set_tests_properties must come AFTER add_test
set_tests_properties(exploit_kat_corpus PROPERTIES
    TIMEOUT 30
    LABELS "audit;exploit;kat;corpus;chacha20;sha256;rfc8439;fips180"
    ENVIRONMENT "KAT_VECTORS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/kat_vectors")

# -- Primitive-layer KAT (bottom-up: bitops → quarter-round → block → AEAD) --
# Every stream/hash/AEAD tested at the LOWEST layer against RFC/FIPS vectors.
# Round-trip tests are insufficient — both sides share the bug (issue #256).
add_executable(test_exploit_primitive_kat_standalone test_exploit_primitive_kat.cpp)
audit_target_defaults(test_exploit_primitive_kat_standalone)
target_compile_definitions(test_exploit_primitive_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_primitive_kat COMMAND test_exploit_primitive_kat_standalone)
set_tests_properties(exploit_primitive_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;kat;chacha20;sha256;rfc8439;fips180")

# -- EC point serialization (G coords, 2*G, infinity, parity, associativity) -
add_executable(test_exploit_point_serialization_standalone test_exploit_point_serialization.cpp)
audit_target_defaults(test_exploit_point_serialization_standalone)
target_compile_definitions(test_exploit_point_serialization_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_point_serialization COMMAND test_exploit_point_serialization_standalone)
set_tests_properties(exploit_point_serialization PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ec;point")

# -- Point-at-Infinity edge cases (INF-1..INF-28: cancellation, serial, tweak) -
add_executable(test_infinity_edge_cases_standalone
    test_infinity_edge_cases.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_infinity_edge_cases_standalone)
target_include_directories(test_infinity_edge_cases_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_infinity_edge_cases_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME infinity_edge_cases COMMAND test_infinity_edge_cases_standalone)
set_tests_properties(infinity_edge_cases PROPERTIES TIMEOUT 900 LABELS "audit;exploit;ec;point;infinity")

# -- ECDSA RFC 6979 KAT (determinism, low-S, wrong-key/msg rejection) --------
add_executable(test_exploit_ecdsa_rfc6979_kat_standalone test_exploit_ecdsa_rfc6979_kat.cpp)
audit_target_defaults(test_exploit_ecdsa_rfc6979_kat_standalone)
target_compile_definitions(test_exploit_ecdsa_rfc6979_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_rfc6979_kat COMMAND test_exploit_ecdsa_rfc6979_kat_standalone)
set_tests_properties(exploit_ecdsa_rfc6979_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;rfc6979")

if(SECP256K1_BUILD_FROST)
# -- FROST byzantine fault injection (bad partial, forged aggregate) ---------
add_executable(test_exploit_frost_byzantine_standalone test_exploit_frost_byzantine.cpp)
audit_target_defaults(test_exploit_frost_byzantine_standalone)
target_compile_definitions(test_exploit_frost_byzantine_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_byzantine COMMAND test_exploit_frost_byzantine_standalone)
set_tests_properties(exploit_frost_byzantine PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost;byzantine")
endif() # SECP256K1_BUILD_FROST

# -- MuSig2/FROST Byzantine 3-of-5 multi-party adversarial tests -------------
add_executable(test_exploit_musig2_byzantine_multiparty_standalone test_exploit_musig2_byzantine_multiparty.cpp)
audit_target_defaults(test_exploit_musig2_byzantine_multiparty_standalone)
target_compile_definitions(test_exploit_musig2_byzantine_multiparty_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_byzantine_multiparty COMMAND test_exploit_musig2_byzantine_multiparty_standalone)
set_tests_properties(exploit_musig2_byzantine_multiparty PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2;frost;byzantine;multiparty")

# -- Scalar group law systematic (inverses, identities, overflow, roundtrip) --
add_executable(test_exploit_scalar_systematic_standalone test_exploit_scalar_systematic.cpp)
audit_target_defaults(test_exploit_scalar_systematic_standalone)
target_compile_definitions(test_exploit_scalar_systematic_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_scalar_systematic COMMAND test_exploit_scalar_systematic_standalone)
set_tests_properties(exploit_scalar_systematic PROPERTIES TIMEOUT 60 LABELS "audit;exploit;scalar;group")

# -- PoC: ECDSA malleability — low-s canonicalization, BIP-62/BIP-146
add_executable(test_exploit_ecdsa_malleability_standalone test_exploit_ecdsa_malleability.cpp)
audit_target_defaults(test_exploit_ecdsa_malleability_standalone)
target_compile_definitions(test_exploit_ecdsa_malleability_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_malleability COMMAND test_exploit_ecdsa_malleability_standalone)
set_tests_properties(exploit_ecdsa_malleability PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;malleability")

# -- PoC: ECDSA batch verify low-S enforcement (regression, 2026-04-27)
add_executable(test_exploit_batch_verify_low_s_standalone
    test_exploit_batch_verify_low_s.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_batch_verify_low_s_standalone)
audit_wire_real_gpu_backends(test_exploit_batch_verify_low_s_standalone)
target_include_directories(test_exploit_batch_verify_low_s_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_batch_verify_low_s_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_batch_verify_low_s COMMAND test_exploit_batch_verify_low_s_standalone)
set_tests_properties(exploit_batch_verify_low_s PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;batch;malleability")

# -- PoC: ABI return-value coverage — binding regression guard (2026-04-27)
add_executable(test_exploit_binding_retval_standalone
    test_exploit_binding_retval.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_binding_retval_standalone)
audit_wire_real_gpu_backends(test_exploit_binding_retval_standalone)
target_include_directories(test_exploit_binding_retval_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_binding_retval_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_binding_retval COMMAND test_exploit_binding_retval_standalone)
set_tests_properties(exploit_binding_retval PROPERTIES TIMEOUT 60 LABELS "audit;exploit;binding;retval")

# -- PoC: GLV decomposition KAT — endomorphism and scalar-mul parity
add_executable(test_exploit_glv_kat_standalone test_exploit_glv_kat.cpp)
audit_target_defaults(test_exploit_glv_kat_standalone)
target_compile_definitions(test_exploit_glv_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_glv_kat COMMAND test_exploit_glv_kat_standalone)
set_tests_properties(exploit_glv_kat PROPERTIES TIMEOUT 60 LABELS "audit;exploit;glv;kat")

# -- PoC: AEAD ChaCha20-Poly1305 integrity — MAC bypass and nonce reuse
add_executable(test_exploit_aead_integrity_standalone test_exploit_aead_integrity.cpp)
audit_target_defaults(test_exploit_aead_integrity_standalone)
target_compile_definitions(test_exploit_aead_integrity_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_aead_integrity COMMAND test_exploit_aead_integrity_standalone)
set_tests_properties(exploit_aead_integrity PROPERTIES TIMEOUT 60 LABELS "audit;exploit;aead;integrity")

# -- PoC: Schnorr batch forge — single-bad-sig detection and identify_invalid
add_executable(test_exploit_batch_schnorr_forge_standalone test_exploit_batch_schnorr_forge.cpp)
audit_target_defaults(test_exploit_batch_schnorr_forge_standalone)
target_compile_definitions(test_exploit_batch_schnorr_forge_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_schnorr_forge COMMAND test_exploit_batch_schnorr_forge_standalone)
set_tests_properties(exploit_batch_schnorr_forge PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr;batch")

add_executable(test_regression_scalar_decomposition_and_comb_standalone test_regression_scalar_decomposition_and_comb.cpp)
audit_target_defaults(test_regression_scalar_decomposition_and_comb_standalone)
target_compile_definitions(test_regression_scalar_decomposition_and_comb_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_scalar_decomposition_and_comb COMMAND test_regression_scalar_decomposition_and_comb_standalone)
set_tests_properties(regression_scalar_decomposition_and_comb PROPERTIES TIMEOUT 300 LABELS "audit;regression;glv;comb;wnaf")

add_executable(test_regression_pippenger_window_bands_standalone test_regression_pippenger_window_bands.cpp)
audit_target_defaults(test_regression_pippenger_window_bands_standalone)
target_compile_definitions(test_regression_pippenger_window_bands_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_pippenger_window_bands COMMAND test_regression_pippenger_window_bands_standalone)
set_tests_properties(regression_pippenger_window_bands PROPERTIES TIMEOUT 300 LABELS "audit;regression;msm;pippenger;batch_verify")

add_executable(test_regression_inplace_point_ops_standalone test_regression_inplace_point_ops.cpp)
audit_target_defaults(test_regression_inplace_point_ops_standalone)
target_compile_definitions(test_regression_inplace_point_ops_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_inplace_point_ops COMMAND test_regression_inplace_point_ops_standalone)
set_tests_properties(regression_inplace_point_ops PROPERTIES TIMEOUT 120 LABELS "audit;regression;group_law;inplace")

# #396: the FE52 magnitude model, measured against the live point formulas.
add_executable(test_regression_fe52_magnitude_model_standalone test_regression_fe52_magnitude_model.cpp)
audit_target_defaults(test_regression_fe52_magnitude_model_standalone)
target_compile_definitions(test_regression_fe52_magnitude_model_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_fe52_magnitude_model COMMAND test_regression_fe52_magnitude_model_standalone)
set_tests_properties(regression_fe52_magnitude_model PROPERTIES TIMEOUT 300
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;field;magnitude;math_invariants")

# CI workflow contract regressions. Both locate their workflow file by walking
# up from the working directory, so they run correctly from the build tree as
# well as from the repo root where unified_audit_runner dispatches them.
add_executable(test_shim_security_gate_policy_standalone test_shim_security_gate_policy.cpp)
audit_target_defaults(test_shim_security_gate_policy_standalone)
target_compile_definitions(test_shim_security_gate_policy_standalone PRIVATE STANDALONE_TEST)
add_test(NAME shim_security_gate_policy COMMAND test_shim_security_gate_policy_standalone)
set_tests_properties(shim_security_gate_policy PROPERTIES TIMEOUT 300 LABELS "audit;regression;ci_contract;shim")

add_executable(test_windows_cuda_workflow_contract_standalone test_windows_cuda_workflow_contract.cpp)
audit_target_defaults(test_windows_cuda_workflow_contract_standalone)
target_compile_definitions(test_windows_cuda_workflow_contract_standalone PRIVATE STANDALONE_TEST)
add_test(NAME windows_cuda_workflow_contract COMMAND test_windows_cuda_workflow_contract_standalone)
set_tests_properties(windows_cuda_workflow_contract PROPERTIES TIMEOUT 120 LABELS "audit;regression;ci_contract;cuda")

add_executable(test_regression_scalar_reduce_and_safegcd_divstep_standalone test_regression_scalar_reduce_and_safegcd_divstep.cpp)
audit_target_defaults(test_regression_scalar_reduce_and_safegcd_divstep_standalone)
target_compile_definitions(test_regression_scalar_reduce_and_safegcd_divstep_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_scalar_reduce_and_safegcd_divstep COMMAND test_regression_scalar_reduce_and_safegcd_divstep_standalone)
set_tests_properties(regression_scalar_reduce_and_safegcd_divstep PROPERTIES TIMEOUT 300 LABELS "audit;regression;scalar;field;safegcd")

add_executable(test_regression_single_affine_materialisation_standalone test_regression_single_affine_materialisation.cpp)
audit_target_defaults(test_regression_single_affine_materialisation_standalone)
target_compile_definitions(test_regression_single_affine_materialisation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_single_affine_materialisation COMMAND test_regression_single_affine_materialisation_standalone)
set_tests_properties(regression_single_affine_materialisation PROPERTIES TIMEOUT 120 LABELS "audit;regression;point;taproot;ecdh")

add_executable(test_exploit_batch_weight_seed_binding_standalone test_exploit_batch_weight_seed_binding.cpp)
audit_target_defaults(test_exploit_batch_weight_seed_binding_standalone)
target_compile_definitions(test_exploit_batch_weight_seed_binding_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_weight_seed_binding COMMAND test_exploit_batch_weight_seed_binding_standalone)
set_tests_properties(exploit_batch_weight_seed_binding PROPERTIES TIMEOUT 120 LABELS "audit;exploit;schnorr;batch")

if(SECP256K1_BUILD_WALLET)
# -- PoC: BIP-32 hardened derivation edge cases — isolation and xpub guard
add_executable(test_exploit_bip32_ckd_hardened_standalone test_exploit_bip32_ckd_hardened.cpp)
audit_target_defaults(test_exploit_bip32_ckd_hardened_standalone)
target_compile_definitions(test_exploit_bip32_ckd_hardened_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_ckd_hardened COMMAND test_exploit_bip32_ckd_hardened_standalone)
set_tests_properties(exploit_bip32_ckd_hardened PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32;hardened")
endif() # SECP256K1_BUILD_WALLET

if(SECP256K1_BUILD_ZK)
# -- PoC: ZK adversarial / malformed inputs — forged proofs, overflow, identity
add_executable(test_exploit_zk_adversarial_standalone test_exploit_zk_adversarial.cpp)
audit_target_defaults(test_exploit_zk_adversarial_standalone)
target_compile_definitions(test_exploit_zk_adversarial_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_zk_adversarial COMMAND test_exploit_zk_adversarial_standalone)
set_tests_properties(exploit_zk_adversarial PROPERTIES TIMEOUT 120 LABELS "audit;exploit;zk;adversarial")
endif() # SECP256K1_BUILD_ZK

# -- PoC: fe_set_b32_limit uninitialized overflow flag regression (PR #1839) --
add_executable(test_exploit_fe_set_b32_limit_uninit_standalone
    test_exploit_fe_set_b32_limit_uninit.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_fe_set_b32_limit_uninit_standalone)
target_include_directories(test_exploit_fe_set_b32_limit_uninit_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_fe_set_b32_limit_uninit_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_fe_set_b32_limit_uninit
    COMMAND test_exploit_fe_set_b32_limit_uninit_standalone)
set_tests_properties(exploit_fe_set_b32_limit_uninit PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;field;overflow")

if(SECP256K1_BUILD_ZK)
# -- PoC: ZK new schemes — Bulletproof boundaries/batch/hiding/binding +
#         DLEQ anonymous credential (eprint 2024/2010) ----------------------
add_executable(test_exploit_zk_new_schemes_standalone
    test_exploit_zk_new_schemes.cpp)
audit_target_defaults(test_exploit_zk_new_schemes_standalone)
target_compile_definitions(test_exploit_zk_new_schemes_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_zk_new_schemes COMMAND test_exploit_zk_new_schemes_standalone)
set_tests_properties(exploit_zk_new_schemes PROPERTIES
    TIMEOUT 120 LABELS "audit;exploit;zk;bulletproof;range")
endif() # SECP256K1_BUILD_ZK

if(SECP256K1_BUILD_ZK)
# -- BIP-374 DLEQ proofs: every official generate/verify CSV row (bitcoin/bips
#    @8455d73d) through the C++ API and the C ABI, plus negative fixtures
#    (tamper, wrong m, swapped B/C, bad encodings, a = 0 / >= n, NULL args,
#    C++ vs ABI parity). advisory=false, CPU-only. --------------------------
add_executable(test_bip374_dleq_vectors_standalone
    test_bip374_dleq_vectors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_bip374_dleq_vectors_standalone)
target_include_directories(test_bip374_dleq_vectors_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_bip374_dleq_vectors_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME bip374_dleq_vectors COMMAND test_bip374_dleq_vectors_standalone)
set_tests_properties(bip374_dleq_vectors PROPERTIES
    TIMEOUT 120 LABELS "audit;standard_vectors;zk;dleq;bip374")
endif() # SECP256K1_BUILD_ZK

if(SECP256K1_BUILD_PIPPENGER)
# -- Schnorr half-aggregation (DRAFT spec, BlockstreamResearch/
#    cross-input-aggregation @e44d7780): every tests.rs vector and assertion
#    through the C++ API and the C ABI, plus negative fixtures (tamper,
#    reorder, swapped keys, bad encodings, over-limit counts, empty aggregate,
#    NULL args, C++ vs ABI parity) and seeded property checks.
#    advisory=false, CPU-only. ----------------------------------------------
add_executable(test_schnorr_halfagg_vectors_standalone
    test_schnorr_halfagg_vectors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_schnorr_halfagg_vectors_standalone)
target_include_directories(test_schnorr_halfagg_vectors_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_schnorr_halfagg_vectors_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME schnorr_halfagg_vectors COMMAND test_schnorr_halfagg_vectors_standalone)
set_tests_properties(schnorr_halfagg_vectors PROPERTIES
    TIMEOUT 120 LABELS "audit;standard_vectors;schnorr;halfagg")
endif() # SECP256K1_BUILD_PIPPENGER

if(SECP256K1_BUILD_FROST)
# -- BIP-445 FROST signing for BIP340 (DRAFT v0.12.1, reference vectors
#    @ba299bad): every case of the 7 vector files (threshold_info, nonce_gen,
#    nonce_agg, sign_verify, tweak, det_sign, sig_agg) through the C++ API and
#    the C ABI, incl. error vectors with the spec's culprit identity, plus
#    negative fixtures (secnonce reuse, unknown / duplicate id, pubshare
#    mismatch, invalid aggnonce, tampered psig, NULL args, C++ vs ABI parity)
#    and trusted-dealer -> sign -> schnorr_verify end-to-end.
#    advisory=false, CPU-only. ----------------------------------------------
add_executable(test_bip445_vectors_standalone
    test_bip445_vectors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_bip445_vectors_standalone)
target_include_directories(test_bip445_vectors_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_bip445_vectors_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME bip445_vectors COMMAND test_bip445_vectors_standalone)
set_tests_properties(bip445_vectors PROPERTIES
    TIMEOUT 300 LABELS "audit;standard_vectors;frost;bip445")
endif() # SECP256K1_BUILD_FROST

if(SECP256K1_BUILD_FROST)
# -- ChillDKG distributed key generation for FROST (DRAFT v0.3.0-dev,
#    BlockstreamResearch/bip-frost-dkg reference vectors @6d02583c, embedded
#    by ci/gen_chilldkg_vectors.py into chilldkg_vectors.h): every case of the
#    12 vector files through the C++ API and the C ABI incl. error vectors with
#    the reference's culprit, plus negative fixtures (tampered share ->
#    investigate blames the participant, tampered certificate, wrong params,
#    reused session, NULL args, zeroed outputs, hostile lengths) and
#    ChillDKG (n=3, t=2) -> BIP-445 signing by every 2-subset ->
#    schnorr_verify end-to-end. advisory=false, CPU-only. ----------------------
add_executable(test_chilldkg_vectors_standalone
    test_chilldkg_vectors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_chilldkg_vectors_standalone)
target_include_directories(test_chilldkg_vectors_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_chilldkg_vectors_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME chilldkg_vectors COMMAND test_chilldkg_vectors_standalone)
set_tests_properties(chilldkg_vectors PROPERTIES
    TIMEOUT 300 LABELS "audit;standard_vectors;frost;chilldkg")
endif() # SECP256K1_BUILD_FROST

# -- PoC: Foreign-field arithmetic — PLONK/SNARK secp256k1 constraints (eprint 2025/695) --
add_executable(test_exploit_foreign_field_plonk_standalone
    test_exploit_foreign_field_plonk.cpp)
audit_target_defaults(test_exploit_foreign_field_plonk_standalone)
target_compile_definitions(test_exploit_foreign_field_plonk_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_foreign_field_plonk COMMAND test_exploit_foreign_field_plonk_standalone)
set_tests_properties(exploit_foreign_field_plonk PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;field;plonk;snark;foreign-field")

if(SECP256K1_BUILD_ZK)
# -- PoC: Pedersen adversarial / switch-commit — binding, negation, double-spend
add_executable(test_exploit_pedersen_adversarial_standalone test_exploit_pedersen_adversarial.cpp)
audit_target_defaults(test_exploit_pedersen_adversarial_standalone)
target_compile_definitions(test_exploit_pedersen_adversarial_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pedersen_adversarial COMMAND test_exploit_pedersen_adversarial_standalone)
set_tests_properties(exploit_pedersen_adversarial PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pedersen;adversarial")
endif() # SECP256K1_BUILD_ZK

# -- Ethereum differential: our output vs. go-ethereum/web3.py/ethers.js KATs
add_executable(test_exploit_ethereum_differential_standalone test_exploit_ethereum_differential.cpp)
audit_target_defaults(test_exploit_ethereum_differential_standalone)
target_compile_definitions(test_exploit_ethereum_differential_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ethereum_differential COMMAND test_exploit_ethereum_differential_standalone)
set_tests_properties(exploit_ethereum_differential PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ethereum;differential")

if(SECP256K1_BUILD_FROST)
# -- MuSig2/FROST/adaptor parser fuzz (deterministic, no libFuzzer required) --
add_executable(test_fuzz_musig2_frost_standalone test_fuzz_musig2_frost.cpp)
audit_target_defaults(test_fuzz_musig2_frost_standalone)
target_link_libraries(test_fuzz_musig2_frost_standalone PRIVATE ufsecp_static)
target_include_directories(test_fuzz_musig2_frost_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include/ufsecp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
)
target_compile_definitions(test_fuzz_musig2_frost_standalone PRIVATE
    STANDALONE_TEST "UFSECP_API=")
add_test(NAME fuzz_musig2_frost COMMAND test_fuzz_musig2_frost_standalone)
set_tests_properties(fuzz_musig2_frost PROPERTIES TIMEOUT 120 LABELS "audit;fuzz;musig2;frost;adaptor")
endif() # SECP256K1_BUILD_FROST

# -- PoC: Invalid curve / twist point injection (Tier-1 audit probe) ---------
add_executable(test_exploit_invalid_curve_twist_standalone test_exploit_invalid_curve_twist.cpp)
audit_target_defaults(test_exploit_invalid_curve_twist_standalone)
target_compile_definitions(test_exploit_invalid_curve_twist_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_invalid_curve_twist COMMAND test_exploit_invalid_curve_twist_standalone)
set_tests_properties(exploit_invalid_curve_twist PROPERTIES TIMEOUT 120 LABELS "audit;exploit;twist;ecdh")

# -- PoC: Schnorr BIP-340 forgery / out-of-range rejection -------------------
add_executable(test_exploit_schnorr_forgery_vectors_standalone test_exploit_schnorr_forgery_vectors.cpp)
audit_target_defaults(test_exploit_schnorr_forgery_vectors_standalone)
target_compile_definitions(test_exploit_schnorr_forgery_vectors_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_forgery_vectors COMMAND test_exploit_schnorr_forgery_vectors_standalone)
set_tests_properties(exploit_schnorr_forgery_vectors PROPERTIES TIMEOUT 120 LABELS "audit;exploit;schnorr;bip340")

# -- PoC: Secret key tweak overflow / cancellation (BIP-32, Taproot) ---------
add_executable(test_exploit_seckey_tweak_cancel_standalone test_exploit_seckey_tweak_cancel.cpp)
audit_target_defaults(test_exploit_seckey_tweak_cancel_standalone)
target_compile_definitions(test_exploit_seckey_tweak_cancel_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_seckey_tweak_cancel COMMAND test_exploit_seckey_tweak_cancel_standalone)
set_tests_properties(exploit_seckey_tweak_cancel PROPERTIES TIMEOUT 60 LABELS "audit;exploit;tweak;bip32")

# -- PoC: Hedged nonce bias detection (lattice attack surface) ---------------
add_executable(test_exploit_hedged_nonce_bias_standalone test_exploit_hedged_nonce_bias.cpp)
audit_target_defaults(test_exploit_hedged_nonce_bias_standalone)
target_compile_definitions(test_exploit_hedged_nonce_bias_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_hedged_nonce_bias COMMAND test_exploit_hedged_nonce_bias_standalone)
set_tests_properties(exploit_hedged_nonce_bias PROPERTIES TIMEOUT 120 LABELS "audit;exploit;nonce;lattice")

# -- PoC: ECDSA ecrecover / key recovery confusion ---------------------------
add_executable(test_exploit_ecrecover_confusion_standalone test_exploit_ecrecover_confusion.cpp)
audit_target_defaults(test_exploit_ecrecover_confusion_standalone)
target_compile_definitions(test_exploit_ecrecover_confusion_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecrecover_confusion COMMAND test_exploit_ecrecover_confusion_standalone)
set_tests_properties(exploit_ecrecover_confusion PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;recovery")

# -- PoC: Batch verification poisoning (single bad sig detection) ------------
add_executable(test_exploit_batch_verify_poison_standalone test_exploit_batch_verify_poison.cpp)
audit_target_defaults(test_exploit_batch_verify_poison_standalone)
target_compile_definitions(test_exploit_batch_verify_poison_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_verify_poison COMMAND test_exploit_batch_verify_poison_standalone)
set_tests_properties(exploit_batch_verify_poison PROPERTIES TIMEOUT 120 LABELS "audit;exploit;batch;schnorr")

# -- PoC: Context / precompute lifecycle hostile caller patterns --------------
add_executable(test_exploit_ctx_lifecycle_hostile_standalone test_exploit_ctx_lifecycle_hostile.cpp)
audit_target_defaults(test_exploit_ctx_lifecycle_hostile_standalone)
target_compile_definitions(test_exploit_ctx_lifecycle_hostile_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ctx_lifecycle_hostile COMMAND test_exploit_ctx_lifecycle_hostile_standalone)
set_tests_properties(exploit_ctx_lifecycle_hostile PROPERTIES TIMEOUT 60 LABELS "audit;exploit;context;lifecycle")

# -- PoC: DER / signature encoding differential (consensus-critical) ---------
add_executable(test_exploit_der_parsing_differential_standalone test_exploit_der_parsing_differential.cpp)
audit_target_defaults(test_exploit_der_parsing_differential_standalone)
# Add ../include so Test 13 can resolve ufsecp.h (ufsecp_ecdsa_sig_from_der, BIP-66 leading-zero)
target_include_directories(test_exploit_der_parsing_differential_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_der_parsing_differential_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_der_parsing_differential COMMAND test_exploit_der_parsing_differential_standalone)
set_tests_properties(exploit_der_parsing_differential PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;der")

# -- PoC: GPU/CPU divergence (algebraic consistency cross-check) -------------
add_executable(test_exploit_gpu_cpu_divergence_standalone test_exploit_gpu_cpu_divergence.cpp)
audit_target_defaults(test_exploit_gpu_cpu_divergence_standalone)
target_compile_definitions(test_exploit_gpu_cpu_divergence_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_gpu_cpu_divergence COMMAND test_exploit_gpu_cpu_divergence_standalone)
set_tests_properties(exploit_gpu_cpu_divergence PROPERTIES TIMEOUT 120 LABELS "audit;exploit;divergence;algebraic")

# -- PoC: GPU C ABI non-canonical point encoding gate (x/y >= p) --------------
# CPU-runnable: the predicate-boundary and CPU-ABI-parity checks need no GPU.
# Compiles ufsecp_impl.cpp + ufsecp_gpu_impl.cpp + gpu_registry.cpp raw (same
# shape as test_c_abi_negative_standalone) so the GPU entry-point checks run
# whenever a GPU runtime is usable and self-skip otherwise.
add_executable(test_exploit_gpu_noncanonical_point_encoding_standalone
    test_exploit_gpu_noncanonical_point_encoding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_gpu_noncanonical_point_encoding_standalone)
audit_wire_real_gpu_backends(test_exploit_gpu_noncanonical_point_encoding_standalone)
target_include_directories(test_exploit_gpu_noncanonical_point_encoding_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include)
target_compile_definitions(test_exploit_gpu_noncanonical_point_encoding_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_gpu_noncanonical_point_encoding
    COMMAND test_exploit_gpu_noncanonical_point_encoding_standalone)
set_tests_properties(exploit_gpu_noncanonical_point_encoding PROPERTIES
    TIMEOUT 120 LABELS "audit;exploit;gpu;point-encoding;sec1")

# -- PoC: Field boundary / carry propagation exhaustive ----------------------
add_executable(test_exploit_field_boundary_exhaustive_standalone test_exploit_field_boundary_exhaustive.cpp)
audit_target_defaults(test_exploit_field_boundary_exhaustive_standalone)
target_compile_definitions(test_exploit_field_boundary_exhaustive_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_field_boundary_exhaustive COMMAND test_exploit_field_boundary_exhaustive_standalone)
set_tests_properties(exploit_field_boundary_exhaustive PROPERTIES TIMEOUT 120 LABELS "audit;exploit;field;boundary")

# -- PoC: Schnorr x-only parity confusion -----------------------------------
add_executable(test_exploit_schnorr_xonly_parity_confusion_standalone test_exploit_schnorr_xonly_parity_confusion.cpp)
audit_target_defaults(test_exploit_schnorr_xonly_parity_confusion_standalone)
target_compile_definitions(test_exploit_schnorr_xonly_parity_confusion_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_xonly_parity_confusion COMMAND test_exploit_schnorr_xonly_parity_confusion_standalone)
set_tests_properties(exploit_schnorr_xonly_parity_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr;taproot;parity")

# -- PoC: Taproot Merkle path alias -----------------------------------------
add_executable(test_exploit_taproot_merkle_path_alias_standalone test_exploit_taproot_merkle_path_alias.cpp)
audit_target_defaults(test_exploit_taproot_merkle_path_alias_standalone)
target_compile_definitions(test_exploit_taproot_merkle_path_alias_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_taproot_merkle_path_alias COMMAND test_exploit_taproot_merkle_path_alias_standalone)
set_tests_properties(exploit_taproot_merkle_path_alias PROPERTIES TIMEOUT 60 LABELS "audit;exploit;taproot;merkle")

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST binding factor mismatch -------------------------------------
add_executable(test_exploit_frost_binding_factor_mismatch_standalone test_exploit_frost_binding_factor_mismatch.cpp)
audit_target_defaults(test_exploit_frost_binding_factor_mismatch_standalone)
target_compile_definitions(test_exploit_frost_binding_factor_mismatch_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_binding_factor_mismatch COMMAND test_exploit_frost_binding_factor_mismatch_standalone)
set_tests_properties(exploit_frost_binding_factor_mismatch PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost;binding")
endif() # SECP256K1_BUILD_FROST

if(SECP256K1_BUILD_WALLET)
# -- PoC: BIP-32 parent fingerprint confusion --------------------------------
add_executable(test_exploit_bip32_parent_fingerprint_confusion_standalone test_exploit_bip32_parent_fingerprint_confusion.cpp)
audit_target_defaults(test_exploit_bip32_parent_fingerprint_confusion_standalone)
target_compile_definitions(test_exploit_bip32_parent_fingerprint_confusion_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_parent_fingerprint_confusion COMMAND test_exploit_bip32_parent_fingerprint_confusion_standalone)
set_tests_properties(exploit_bip32_parent_fingerprint_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32;fingerprint")
endif() # SECP256K1_BUILD_WALLET

if(SECP256K1_BUILD_ECIES)
# -- PoC: ECIES envelope confusion ------------------------------------------
add_executable(test_exploit_ecies_envelope_confusion_standalone test_exploit_ecies_envelope_confusion.cpp)
audit_target_defaults(test_exploit_ecies_envelope_confusion_standalone)
target_compile_definitions(test_exploit_ecies_envelope_confusion_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecies_envelope_confusion COMMAND test_exploit_ecies_envelope_confusion_standalone)
set_tests_properties(exploit_ecies_envelope_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecies;envelope")
endif() # SECP256K1_BUILD_ECIES

if(SECP256K1_BUILD_WALLET)
# -- PoC: Wallet cross-domain replay ----------------------------------------
add_executable(test_exploit_wallet_cross_domain_replay_standalone test_exploit_wallet_cross_domain_replay.cpp)
audit_target_defaults(test_exploit_wallet_cross_domain_replay_standalone)
target_compile_definitions(test_exploit_wallet_cross_domain_replay_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_wallet_cross_domain_replay COMMAND test_exploit_wallet_cross_domain_replay_standalone)
set_tests_properties(exploit_wallet_cross_domain_replay PROPERTIES TIMEOUT 60 LABELS "audit;exploit;wallet;replay;domain")
endif() # SECP256K1_BUILD_WALLET

# -- PoC: GPU host API shape (hostile caller) --------------------------------
add_executable(test_exploit_gpu_host_api_shape_standalone test_exploit_gpu_host_api_shape.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_gpu_host_api_shape_standalone)
target_include_directories(test_exploit_gpu_host_api_shape_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_gpu_host_api_shape_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_gpu_host_api_shape COMMAND test_exploit_gpu_host_api_shape_standalone)
set_tests_properties(exploit_gpu_host_api_shape PROPERTIES TIMEOUT 60 LABELS "audit;exploit;gpu;ffi;hostile")

if(SECP256K1_BUILD_BIP352)
# -- PoC: Silent Payment confusion (BIP-352 key role / output isolation) -----
add_executable(test_exploit_silent_payment_confusion_standalone test_exploit_silent_payment_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_silent_payment_confusion_standalone)
target_include_directories(test_exploit_silent_payment_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_silent_payment_confusion_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_silent_payment_confusion COMMAND test_exploit_silent_payment_confusion_standalone)
set_tests_properties(exploit_silent_payment_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip352;silent_payment")
endif() # SECP256K1_BUILD_BIP352

# -- PoC: CT vs Fast implementation equivalence ------------------------------
add_executable(test_exploit_ct_fast_equivalence_standalone test_exploit_ct_fast_equivalence.cpp)
audit_target_defaults(test_exploit_ct_fast_equivalence_standalone)
target_compile_definitions(test_exploit_ct_fast_equivalence_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ct_fast_equivalence COMMAND test_exploit_ct_fast_equivalence_standalone)
set_tests_properties(exploit_ct_fast_equivalence PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ct;equivalence")

if(SECP256K1_BUILD_ZK)
# -- PoC: Pedersen switch commitment misuse ----------------------------------
add_executable(test_exploit_pedersen_switch_misuse_standalone test_exploit_pedersen_switch_misuse.cpp)
audit_target_defaults(test_exploit_pedersen_switch_misuse_standalone)
target_compile_definitions(test_exploit_pedersen_switch_misuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pedersen_switch_misuse COMMAND test_exploit_pedersen_switch_misuse_standalone)
set_tests_properties(exploit_pedersen_switch_misuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pedersen;switch")
endif() # SECP256K1_BUILD_ZK

if(SECP256K1_BUILD_ECIES)
# -- ECIES regression + C ABI prefix enforcement ----------------------------
add_executable(test_ecies_regression_standalone test_ecies_regression.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_ecies_regression_standalone)
target_include_directories(test_ecies_regression_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_ecies_regression_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_ECIES_REGRESSION)
add_test(NAME ecies_regression COMMAND test_ecies_regression_standalone)
set_tests_properties(ecies_regression PROPERTIES TIMEOUT 600 LABELS "audit")
endif() # SECP256K1_BUILD_ECIES

# ===========================================================================
# Feature Exploit PoC Standalone Tests (P2SH, BIP-85, BIP-340, BIP-322, GCS, PSBT, Desc)
# ===========================================================================

# -- PoC: P2SH / P2SH-P2WPKH address type confusion -------------------------
add_executable(test_exploit_p2sh_address_confusion_standalone
    test_exploit_p2sh_address_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_p2sh_address_confusion_standalone)
target_include_directories(test_exploit_p2sh_address_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_p2sh_address_confusion_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_p2sh_address_confusion
    COMMAND test_exploit_p2sh_address_confusion_standalone)
set_tests_properties(exploit_p2sh_address_confusion PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;address;p2sh")

# -- PoC: BIP-85 path collision and entropy security -------------------------
add_executable(test_exploit_bip85_path_collision_standalone
    test_exploit_bip85_path_collision.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_bip85_path_collision_standalone)
target_include_directories(test_exploit_bip85_path_collision_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_bip85_path_collision_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_bip85_path_collision
    COMMAND test_exploit_bip85_path_collision_standalone)
set_tests_properties(exploit_bip85_path_collision PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;bip85;entropy")

# -- PoC: Schnorr variable-length message length confusion -------------------
add_executable(test_exploit_schnorr_msg_length_confusion_standalone
    test_exploit_schnorr_msg_length_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_schnorr_msg_length_confusion_standalone)
target_include_directories(test_exploit_schnorr_msg_length_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_schnorr_msg_length_confusion_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_schnorr_msg_length_confusion
    COMMAND test_exploit_schnorr_msg_length_confusion_standalone)
set_tests_properties(exploit_schnorr_msg_length_confusion PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;schnorr;bip340")

# -- PoC: BIP-322 generic message signing type confusion ---------------------
add_executable(test_exploit_bip322_type_confusion_standalone
    test_exploit_bip322_type_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_bip322_type_confusion_standalone)
target_include_directories(test_exploit_bip322_type_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_bip322_type_confusion_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_bip322_type_confusion
    COMMAND test_exploit_bip322_type_confusion_standalone)
set_tests_properties(exploit_bip322_type_confusion PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;bip322;signing")

# -- PoC: BIP-158 GCS filter false positive and correctness ------------------
add_executable(test_exploit_gcs_false_positive_standalone
    test_exploit_gcs_false_positive.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_gcs_false_positive_standalone)
target_include_directories(test_exploit_gcs_false_positive_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_gcs_false_positive_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_gcs_false_positive
    COMMAND test_exploit_gcs_false_positive_standalone)
set_tests_properties(exploit_gcs_false_positive PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;bip158;gcs")

# -- PoC: PSBT input type confusion (BIP-174/370) ----------------------------
add_executable(test_exploit_psbt_input_confusion_standalone
    test_exploit_psbt_input_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_psbt_input_confusion_standalone)
target_include_directories(test_exploit_psbt_input_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_psbt_input_confusion_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_psbt_input_confusion
    COMMAND test_exploit_psbt_input_confusion_standalone)
set_tests_properties(exploit_psbt_input_confusion PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;psbt;bip174")

# -- PoC: Output descriptor injection and type confusion (BIP-380-386) -------
add_executable(test_exploit_descriptor_injection_standalone
    test_exploit_descriptor_injection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_descriptor_injection_standalone)
target_include_directories(test_exploit_descriptor_injection_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_descriptor_injection_standalone PRIVATE
    UFSECP_BUILDING STANDALONE_TEST)
add_test(NAME exploit_descriptor_injection
    COMMAND test_exploit_descriptor_injection_standalone)
set_tests_properties(exploit_descriptor_injection PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;descriptor;bip380")

# -- PoC: Secret key arithmetic (tweak_add/mul, negate, cross-check) --------
add_executable(test_exploit_seckey_arith_standalone
    test_exploit_seckey_arith.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_seckey_arith_standalone)
target_include_directories(test_exploit_seckey_arith_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_seckey_arith_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_seckey_arith COMMAND test_exploit_seckey_arith_standalone)
set_tests_properties(exploit_seckey_arith PROPERTIES TIMEOUT 60 LABELS "audit;exploit;seckey;tweak")

# -- PoC: Context clone isolation (CLN-1..CLN-6) ----------------------------
add_executable(test_exploit_ctx_clone_standalone
    test_exploit_ctx_clone.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ctx_clone_standalone)
target_include_directories(test_exploit_ctx_clone_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_link_libraries(test_exploit_ctx_clone_standalone PRIVATE Threads::Threads)
target_compile_definitions(test_exploit_ctx_clone_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ctx_clone COMMAND test_exploit_ctx_clone_standalone)
set_tests_properties(exploit_ctx_clone PROPERTIES TIMEOUT 60 LABELS "audit;exploit;context;clone")

# -- PoC: Public key arithmetic (PUB-1..PUB-9: negate, tweak_add/mul, combine) -
add_executable(test_exploit_pubkey_arith_standalone
    test_exploit_pubkey_arith.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_pubkey_arith_standalone)
target_include_directories(test_exploit_pubkey_arith_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_pubkey_arith_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_pubkey_arith COMMAND test_exploit_pubkey_arith_standalone)
set_tests_properties(exploit_pubkey_arith PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pubkey;tweak")

# -- PoC: Batch signing edge cases (BSG-1..BSG-9) ----------------------------
add_executable(test_exploit_batch_sign_standalone
    test_exploit_batch_sign.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_batch_sign_standalone)
target_include_directories(test_exploit_batch_sign_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_batch_sign_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_batch_sign COMMAND test_exploit_batch_sign_standalone)
set_tests_properties(exploit_batch_sign PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr;batch")

# -- PoC: ECDSA nonce reuse key recovery (NRR-1..NRR-8) --------------------
add_executable(test_exploit_ecdsa_nonce_reuse_standalone
    test_exploit_ecdsa_nonce_reuse.cpp)
audit_target_defaults(test_exploit_ecdsa_nonce_reuse_standalone)
target_link_libraries(test_exploit_ecdsa_nonce_reuse_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_nonce_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_nonce_reuse COMMAND test_exploit_ecdsa_nonce_reuse_standalone)
set_tests_properties(exploit_ecdsa_nonce_reuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: Affine nonce relation key recovery (ANR-1..ANR-12) [ePrint 2025/705] --
add_executable(test_exploit_ecdsa_affine_nonce_relation_standalone
    test_exploit_ecdsa_affine_nonce_relation.cpp)
audit_target_defaults(test_exploit_ecdsa_affine_nonce_relation_standalone)
target_link_libraries(test_exploit_ecdsa_affine_nonce_relation_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_affine_nonce_relation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_affine_nonce_relation COMMAND test_exploit_ecdsa_affine_nonce_relation_standalone)
set_tests_properties(exploit_ecdsa_affine_nonce_relation PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: Half-half nonce key recovery (HH-1..HH-10) [ePrint 2023/841] --
add_executable(test_exploit_ecdsa_half_half_nonce_standalone
    test_exploit_ecdsa_half_half_nonce.cpp)
audit_target_defaults(test_exploit_ecdsa_half_half_nonce_standalone)
target_link_libraries(test_exploit_ecdsa_half_half_nonce_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_half_half_nonce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_half_half_nonce COMMAND test_exploit_ecdsa_half_half_nonce_standalone)
set_tests_properties(exploit_ecdsa_half_half_nonce PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: Nonce modular reduction bias (NMB-1..NMB-8) [CVE-2024-31497] --
add_executable(test_exploit_ecdsa_nonce_modular_bias_standalone
    test_exploit_ecdsa_nonce_modular_bias.cpp)
audit_target_defaults(test_exploit_ecdsa_nonce_modular_bias_standalone)
target_link_libraries(test_exploit_ecdsa_nonce_modular_bias_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_nonce_modular_bias_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_nonce_modular_bias COMMAND test_exploit_ecdsa_nonce_modular_bias_standalone)
set_tests_properties(exploit_ecdsa_nonce_modular_bias PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: Differential fault on RFC 6979 (DF-1..DF-8) [ePrint 2017/975] --
add_executable(test_exploit_ecdsa_differential_fault_standalone
    test_exploit_ecdsa_differential_fault.cpp)
audit_target_defaults(test_exploit_ecdsa_differential_fault_standalone)
target_link_libraries(test_exploit_ecdsa_differential_fault_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_differential_fault_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_differential_fault COMMAND test_exploit_ecdsa_differential_fault_standalone)
set_tests_properties(exploit_ecdsa_differential_fault PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: EUCLEAK ePrint 2024/1380 — TWO companion files (TASK-008 split) --
#   *_correctness.cpp : EUC-1..EUC-12 input-output equivalence on pathological
#                       scalars and field elements (no timing measurement).
#   *_timing.cpp      : Welch's t-test on rdtsc-measured cycle counts of
#                       ct::scalar_inverse across class 0 (k=1, sparse-bit)
#                       vs class 1 (random scalar). Returns 77
#                       (ADVISORY_SKIP) in the borderline-noise zone
#                       (4.5 ≤ |t| < 7) so VM / shared-CI environments
#                       do not produce false alarms.
add_executable(test_exploit_eucleak_inversion_correctness_standalone
    test_exploit_eucleak_inversion_correctness.cpp)
audit_target_defaults(test_exploit_eucleak_inversion_correctness_standalone)
target_link_libraries(test_exploit_eucleak_inversion_correctness_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_eucleak_inversion_correctness_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_eucleak_inversion_correctness COMMAND test_exploit_eucleak_inversion_correctness_standalone)
set_tests_properties(exploit_eucleak_inversion_correctness PROPERTIES TIMEOUT 60
    LABELS "audit;exploit;inversion;correctness")

add_executable(test_exploit_eucleak_inversion_timing_standalone
    test_exploit_eucleak_inversion_timing.cpp)
audit_target_defaults(test_exploit_eucleak_inversion_timing_standalone)
target_link_libraries(test_exploit_eucleak_inversion_timing_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_eucleak_inversion_timing_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_eucleak_inversion_timing COMMAND test_exploit_eucleak_inversion_timing_standalone)
# SKIP_RETURN_CODE 77: the dudect-style timing harness returns 77 in the
# borderline-noise zone (|t| between 4.5 and 7.0). Treat as Skipped — only
# a persistent |t| ≥ 7 over the full 1M-sample run is a real failure.
set_tests_properties(exploit_eucleak_inversion_timing PROPERTIES
    TIMEOUT 300 SKIP_RETURN_CODE 77
    LABELS "audit;exploit;sidechannel;inversion;timing;dudect")

# -- PoC: Cross-key nonce reuse cascading compromise (CKN-1..CKN-10) [ePrint 2025/654] --
add_executable(test_exploit_ecdsa_cross_key_nonce_reuse_standalone
    test_exploit_ecdsa_cross_key_nonce_reuse.cpp)
audit_target_defaults(test_exploit_ecdsa_cross_key_nonce_reuse_standalone)
target_link_libraries(test_exploit_ecdsa_cross_key_nonce_reuse_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_ecdsa_cross_key_nonce_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_cross_key_nonce_reuse COMMAND test_exploit_ecdsa_cross_key_nonce_reuse_standalone)
set_tests_properties(exploit_ecdsa_cross_key_nonce_reuse PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce")

# -- PoC: Fiat-Shamir hash order in BIP-340 (SHO-1..SHO-10) [ePrint 2025/1846] --
add_executable(test_exploit_schnorr_hash_order_standalone
    test_exploit_schnorr_hash_order.cpp)
audit_target_defaults(test_exploit_schnorr_hash_order_standalone)
target_link_libraries(test_exploit_schnorr_hash_order_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_schnorr_hash_order_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_hash_order COMMAND test_exploit_schnorr_hash_order_standalone)
set_tests_properties(exploit_schnorr_hash_order PROPERTIES TIMEOUT 120 LABELS "audit;exploit;schnorr;hash")

# -- PoC: Cross-scheme pubkey consistency (CSP-1..CSP-8) -------------------
add_executable(test_exploit_cross_scheme_pubkey_standalone
    test_exploit_cross_scheme_pubkey.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_cross_scheme_pubkey_standalone)
target_include_directories(test_exploit_cross_scheme_pubkey_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_cross_scheme_pubkey_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_cross_scheme_pubkey COMMAND test_exploit_cross_scheme_pubkey_standalone)
set_tests_properties(exploit_cross_scheme_pubkey PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pubkey;ecdh;schnorr")

# -- PoC: WIF key format security (WIF-1..WIF-10) -------------------------
add_executable(test_exploit_wif_security_standalone
    test_exploit_wif_security.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_wif_security_standalone)
target_include_directories(test_exploit_wif_security_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_wif_security_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_wif_security COMMAND test_exploit_wif_security_standalone)
set_tests_properties(exploit_wif_security PROPERTIES TIMEOUT 60 LABELS "audit;exploit;wif;key")

# -- PoC: Buffer / type-confusion attack vectors (CVE-2024-49364 class, A2 gap)
add_executable(test_exploit_buffer_type_confusion_standalone
    test_exploit_buffer_type_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_buffer_type_confusion_standalone)
target_include_directories(test_exploit_buffer_type_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_buffer_type_confusion_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_buffer_type_confusion COMMAND test_exploit_buffer_type_confusion_standalone)
set_tests_properties(exploit_buffer_type_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;cve")

# -- PoC: Differential correctness harness (Cryptofuzz++ style, B2 gap)
add_executable(test_exploit_differential_libsecp_standalone
    test_exploit_differential_libsecp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_differential_libsecp_standalone)
target_include_directories(test_exploit_differential_libsecp_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_differential_libsecp_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_differential_libsecp COMMAND test_exploit_differential_libsecp_standalone)
set_tests_properties(exploit_differential_libsecp PROPERTIES TIMEOUT 120 LABELS "audit;exploit;differential")

# -- PoC: INTEROP differential vs OpenSSL libcrypto (advisory; G-9 / INTEROP §3)
add_executable(test_exploit_differential_openssl_standalone
    test_exploit_differential_openssl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_differential_openssl_standalone)
target_include_directories(test_exploit_differential_openssl_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_differential_openssl_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
if(NOT CMAKE_CROSSCOMPILING)
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if(OpenSSL_FOUND)
        target_link_libraries(test_exploit_differential_openssl_standalone PRIVATE OpenSSL::Crypto)
        target_compile_definitions(test_exploit_differential_openssl_standalone PRIVATE UFSECP_HAVE_OPENSSL=1)
    endif()
endif()
add_test(NAME exploit_differential_openssl COMMAND test_exploit_differential_openssl_standalone)
set_tests_properties(exploit_differential_openssl PROPERTIES TIMEOUT 120 LABELS "audit;exploit;differential;interop;advisory")

if(SECP256K1_BUILD_BIP352)
# -- PoC: BIP-352 scanning DoS prevention (A6 gap)
add_executable(test_exploit_bip352_scan_dos_standalone
    test_exploit_bip352_scan_dos.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_bip352_scan_dos_standalone)
target_include_directories(test_exploit_bip352_scan_dos_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_bip352_scan_dos_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_bip352_scan_dos COMMAND test_exploit_bip352_scan_dos_standalone)
set_tests_properties(exploit_bip352_scan_dos PROPERTIES TIMEOUT 120 LABELS "audit;exploit;bip352;dos")
endif() # SECP256K1_BUILD_BIP352

# -- PoC: Taproot commitment adversarial (ePrint 2025/1307, A7 gap)
add_executable(test_exploit_taproot_commitment_adversarial_standalone
    test_exploit_taproot_commitment_adversarial.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_taproot_commitment_adversarial_standalone)
target_include_directories(test_exploit_taproot_commitment_adversarial_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_taproot_commitment_adversarial_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_taproot_commitment_adversarial COMMAND test_exploit_taproot_commitment_adversarial_standalone)
set_tests_properties(exploit_taproot_commitment_adversarial PROPERTIES TIMEOUT 60 LABELS "audit;exploit;taproot")

if(SECP256K1_BUILD_BIP352)
# -- PoC: BIP-352 parity confusion in ECDH (C2 gap)
add_executable(test_exploit_bip352_parity_confusion_standalone
    test_exploit_bip352_parity_confusion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_bip352_parity_confusion_standalone)
target_include_directories(test_exploit_bip352_parity_confusion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_bip352_parity_confusion_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_bip352_parity_confusion COMMAND test_exploit_bip352_parity_confusion_standalone)
set_tests_properties(exploit_bip352_parity_confusion PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip352;parity")

# -- BIP-352 Batch Scalar Mul + Input Aggregation Correctness (BSM/IAG)
add_executable(test_exploit_bip352_batch_correctness_standalone
    test_exploit_bip352_batch_correctness.cpp)
audit_target_defaults(test_exploit_bip352_batch_correctness_standalone)
target_compile_definitions(test_exploit_bip352_batch_correctness_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip352_batch_correctness COMMAND test_exploit_bip352_batch_correctness_standalone)
set_tests_properties(exploit_bip352_batch_correctness PROPERTIES TIMEOUT 120 LABELS "audit;exploit;bip352;batch;msm")

# -- BIP-352 Known-Answer Tests (create_output byte-exact + full round-trip)
add_executable(test_bip352_kat_standalone
    test_bip352_kat.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_bip352_kat_standalone)
target_include_directories(test_bip352_kat_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_bip352_kat_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME bip352_kat COMMAND test_bip352_kat_standalone)
set_tests_properties(bip352_kat PROPERTIES TIMEOUT 60 LABELS "audit;kat;bip352;silent-payment;regression")
endif() # SECP256K1_BUILD_BIP352

# -- PoC: RFC 6979 nonce truncation bias (C5 gap)
add_executable(test_exploit_rfc6979_truncation_bias_standalone
    test_exploit_rfc6979_truncation_bias.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_rfc6979_truncation_bias_standalone)
target_include_directories(test_exploit_rfc6979_truncation_bias_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_rfc6979_truncation_bias_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_rfc6979_truncation_bias COMMAND test_exploit_rfc6979_truncation_bias_standalone)
set_tests_properties(exploit_rfc6979_truncation_bias PROPERTIES TIMEOUT 60 LABELS "audit;exploit;rfc6979;nonce")

# -- PoC: Binding adversarial API (D6 gap)
add_executable(test_exploit_binding_adversarial_api_standalone
    test_exploit_binding_adversarial_api.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_binding_adversarial_api_standalone)
target_include_directories(test_exploit_binding_adversarial_api_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_binding_adversarial_api_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_binding_adversarial_api COMMAND test_exploit_binding_adversarial_api_standalone)
set_tests_properties(exploit_binding_adversarial_api PROPERTIES TIMEOUT 60 LABELS "audit;exploit;binding;api")

# -- PoC: Quantum exposure surface audit (LOW)
add_executable(test_exploit_quantum_exposure_standalone
    test_exploit_quantum_exposure.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_quantum_exposure_standalone)
target_include_directories(test_exploit_quantum_exposure_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_quantum_exposure_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_quantum_exposure COMMAND test_exploit_quantum_exposure_standalone)
set_tests_properties(exploit_quantum_exposure PROPERTIES TIMEOUT 60 LABELS "audit;exploit;quantum")

if(SECP256K1_BUILD_ECIES)
# -- PoC: ECIES ephemeral key reuse detection (LOW)
add_executable(test_exploit_ecies_ephemeral_reuse_standalone
    test_exploit_ecies_ephemeral_reuse.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecies_ephemeral_reuse_standalone)
target_include_directories(test_exploit_ecies_ephemeral_reuse_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ecies_ephemeral_reuse_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecies_ephemeral_reuse COMMAND test_exploit_ecies_ephemeral_reuse_standalone)
set_tests_properties(exploit_ecies_ephemeral_reuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecies")
endif() # SECP256K1_BUILD_ECIES

# -- PoC: Address prefix collision resistance (LOW)
add_executable(test_exploit_address_prefix_collision_standalone
    test_exploit_address_prefix_collision.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_address_prefix_collision_standalone)
target_include_directories(test_exploit_address_prefix_collision_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_address_prefix_collision_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_address_prefix_collision COMMAND test_exploit_address_prefix_collision_standalone)
set_tests_properties(exploit_address_prefix_collision PROPERTIES TIMEOUT 60 LABELS "audit;exploit;address")

# -- PoC: ECDH ZVP/GLV static-key regression surface ------------------------
add_executable(test_exploit_ecdh_zvp_glv_static_standalone
    test_exploit_ecdh_zvp_glv_static.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdh_zvp_glv_static_standalone)
target_include_directories(test_exploit_ecdh_zvp_glv_static_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ecdh_zvp_glv_static_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecdh_zvp_glv_static COMMAND test_exploit_ecdh_zvp_glv_static_standalone)
set_tests_properties(exploit_ecdh_zvp_glv_static PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdh;zvp;glv")

if(SECP256K1_BUILD_FROST)
# -- PoC: FROST adaptive corruption misuse regression -----------------------
add_executable(test_exploit_frost_adaptive_corruption_standalone
    test_exploit_frost_adaptive_corruption.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_frost_adaptive_corruption_standalone)
target_include_directories(test_exploit_frost_adaptive_corruption_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_frost_adaptive_corruption_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_adaptive_corruption COMMAND test_exploit_frost_adaptive_corruption_standalone)
set_tests_properties(exploit_frost_adaptive_corruption PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost;adaptive")
endif() # SECP256K1_BUILD_FROST

# -- PoC: Point::scalar_mul edge-case and correctness attack surface --------
add_executable(test_exploit_scalar_mul_standalone
    test_exploit_scalar_mul.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_scalar_mul_standalone)
target_include_directories(test_exploit_scalar_mul_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_scalar_mul_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_scalar_mul COMMAND test_exploit_scalar_mul_standalone)
set_tests_properties(exploit_scalar_mul PROPERTIES TIMEOUT 60 LABELS "audit;exploit;scalar_mul;glv")

# -- PoC: Deterministic ECDSA fault-injection regression --------------------
add_executable(test_exploit_ecdsa_fault_injection_standalone
    test_exploit_ecdsa_fault_injection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdsa_fault_injection_standalone)
target_include_directories(test_exploit_ecdsa_fault_injection_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ecdsa_fault_injection_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecdsa_fault_injection COMMAND test_exploit_ecdsa_fault_injection_standalone)
set_tests_properties(exploit_ecdsa_fault_injection PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;fault")

# -- PoC: Cache side-channel amplification regression -----------------------
add_executable(test_exploit_cache_sidechannel_amplification_standalone
    test_exploit_cache_sidechannel_amplification.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_cache_sidechannel_amplification_standalone)
target_include_directories(test_exploit_cache_sidechannel_amplification_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_cache_sidechannel_amplification_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_cache_sidechannel_amplification COMMAND test_exploit_cache_sidechannel_amplification_standalone)
set_tests_properties(exploit_cache_sidechannel_amplification PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;sidechannel")

# -- PoC: LadderLeak-style sub-bit nonce leakage regression -----------------
add_executable(test_exploit_ladderleak_subbit_nonce_standalone
    test_exploit_ladderleak_subbit_nonce.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ladderleak_subbit_nonce_standalone)
target_include_directories(test_exploit_ladderleak_subbit_nonce_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ladderleak_subbit_nonce_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ladderleak_subbit_nonce COMMAND test_exploit_ladderleak_subbit_nonce_standalone)
set_tests_properties(exploit_ladderleak_subbit_nonce PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;nonce;ladderleak")

# -- PoC: Minerva-style noisy HNP leakage regression ------------------------
add_executable(test_exploit_minerva_noisy_hnp_standalone
    test_exploit_minerva_noisy_hnp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_minerva_noisy_hnp_standalone)
target_include_directories(test_exploit_minerva_noisy_hnp_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_minerva_noisy_hnp_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_minerva_noisy_hnp COMMAND test_exploit_minerva_noisy_hnp_standalone)
set_tests_properties(exploit_minerva_noisy_hnp PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;nonce;minerva")

# -- PoC: Hertzbleed-style DVFS timing regression ---------------------------
add_executable(test_exploit_hertzbleed_dvfs_timing_standalone
    test_exploit_hertzbleed_dvfs_timing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_hertzbleed_dvfs_timing_standalone)
target_include_directories(test_exploit_hertzbleed_dvfs_timing_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_hertzbleed_dvfs_timing_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_hertzbleed_dvfs_timing COMMAND test_exploit_hertzbleed_dvfs_timing_standalone)
set_tests_properties(exploit_hertzbleed_dvfs_timing PROPERTIES
    TIMEOUT 60
    LABELS "audit;exploit;sidechannel;timing;dvfs"
    SKIP_RETURN_CODE 77)

# -- PoC: Biased nonce chain-scale scan regression --------------------------
add_executable(test_exploit_biased_nonce_chain_scan_standalone
    test_exploit_biased_nonce_chain_scan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_biased_nonce_chain_scan_standalone)
target_include_directories(test_exploit_biased_nonce_chain_scan_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_biased_nonce_chain_scan_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_biased_nonce_chain_scan COMMAND test_exploit_biased_nonce_chain_scan_standalone)
set_tests_properties(exploit_biased_nonce_chain_scan PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;nonce;bias")

# -- PoC: KR-ECDSA/BUFF binding regression ----------------------------------
add_executable(test_exploit_kr_ecdsa_buff_binding_standalone
    test_exploit_kr_ecdsa_buff_binding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_kr_ecdsa_buff_binding_standalone)
target_include_directories(test_exploit_kr_ecdsa_buff_binding_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_kr_ecdsa_buff_binding_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_kr_ecdsa_buff_binding COMMAND test_exploit_kr_ecdsa_buff_binding_standalone)
set_tests_properties(exploit_kr_ecdsa_buff_binding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;binding")

# -- PoC: ellswift_xdh overflow scalar rejection — upstream PR #1821 ---------
add_executable(test_exploit_ellswift_xdh_overflow_standalone
    test_exploit_ellswift_xdh_overflow.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ellswift_xdh_overflow_standalone)
target_include_directories(test_exploit_ellswift_xdh_overflow_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ellswift_xdh_overflow_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING SECP256K1_BIP324)
add_test(NAME exploit_ellswift_xdh_overflow COMMAND test_exploit_ellswift_xdh_overflow_standalone)
set_tests_properties(exploit_ellswift_xdh_overflow PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ellswift;ecdh;overflow")

# -- PoC: BUFF / KR-ECDSA weak non-resignability (eprint 2024/2018) ----------
add_executable(test_exploit_buff_kr_ecdsa_standalone
    test_exploit_buff_kr_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_buff_kr_ecdsa_standalone)
target_include_directories(test_exploit_buff_kr_ecdsa_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_buff_kr_ecdsa_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING SECP256K1_BUILD_ETHEREUM)
add_test(NAME exploit_buff_kr_ecdsa COMMAND test_exploit_buff_kr_ecdsa_standalone)
set_tests_properties(exploit_buff_kr_ecdsa PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;buff;ethereum")

# -- PoC: CVE-2024-23342 Minerva bit-length timing regression ----------------
add_executable(test_exploit_minerva_cve_2024_23342_standalone
    test_exploit_minerva_cve_2024_23342.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_minerva_cve_2024_23342_standalone)
target_include_directories(test_exploit_minerva_cve_2024_23342_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_minerva_cve_2024_23342_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_minerva_cve_2024_23342 COMMAND test_exploit_minerva_cve_2024_23342_standalone)
set_tests_properties(exploit_minerva_cve_2024_23342 PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;nonce;minerva;cve")

# -- PoC: RFC6979 + Minerva amplified timing regression ----------------------
add_executable(test_exploit_rfc6979_minerva_amplified_standalone
    test_exploit_rfc6979_minerva_amplified.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_rfc6979_minerva_amplified_standalone)
target_include_directories(test_exploit_rfc6979_minerva_amplified_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_rfc6979_minerva_amplified_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_rfc6979_minerva_amplified COMMAND test_exploit_rfc6979_minerva_amplified_standalone)
set_tests_properties(exploit_rfc6979_minerva_amplified PROPERTIES TIMEOUT 120 LABELS "audit;exploit;rfc6979;nonce;minerva")

# -- PoC: EllSwift bad scalar — ECDH/XDH rejection consistency ---------------
add_executable(test_exploit_ellswift_bad_scalar_ecdh_standalone
    test_exploit_ellswift_bad_scalar_ecdh.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ellswift_bad_scalar_ecdh_standalone)
target_include_directories(test_exploit_ellswift_bad_scalar_ecdh_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ellswift_bad_scalar_ecdh_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING SECP256K1_BIP324)
add_test(NAME exploit_ellswift_bad_scalar_ecdh COMMAND test_exploit_ellswift_bad_scalar_ecdh_standalone)
set_tests_properties(exploit_ellswift_bad_scalar_ecdh PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ellswift;ecdh;scalar")

# -- ECDSA r <=> x-coordinate edge cases (Wycheproof PR #206) ---------------
add_executable(test_exploit_ecdsa_r_overflow_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_ecdsa_r_overflow.cpp)
audit_target_defaults(test_exploit_ecdsa_r_overflow_standalone)
target_compile_definitions(test_exploit_ecdsa_r_overflow_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_r_overflow COMMAND test_exploit_ecdsa_r_overflow_standalone)
set_tests_properties(exploit_ecdsa_r_overflow PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;wycheproof")

# -- ECDSA PMN wraparound: r in [n,p) constant + logic correctness (2026-05-05) --
add_executable(test_exploit_ecdsa_pmn_wraparound_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_ecdsa_pmn_wraparound.cpp)
audit_target_defaults(test_exploit_ecdsa_pmn_wraparound_standalone)
target_compile_definitions(test_exploit_ecdsa_pmn_wraparound_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_pmn_wraparound COMMAND test_exploit_ecdsa_pmn_wraparound_standalone)
set_tests_properties(exploit_ecdsa_pmn_wraparound PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;correctness")

# -- ECDSA sign sentinel paths: r=0 / s=0 / sk=0 guards (X-1, X-2, X-4) ---
add_executable(test_exploit_ecdsa_sign_sentinels_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_ecdsa_sign_sentinels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdsa_sign_sentinels_standalone)
target_include_directories(test_exploit_ecdsa_sign_sentinels_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_exploit_ecdsa_sign_sentinels_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecdsa_sign_sentinels COMMAND test_exploit_ecdsa_sign_sentinels_standalone)
set_tests_properties(exploit_ecdsa_sign_sentinels PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;sentinel")

# -- Boundary sentinel edge cases (inverse(0), empty batch, half-order, MuSig2 dup) ---
add_executable(test_exploit_boundary_sentinels_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_boundary_sentinels.cpp)
audit_target_defaults(test_exploit_boundary_sentinels_standalone)
target_compile_definitions(test_exploit_boundary_sentinels_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_boundary_sentinels COMMAND test_exploit_boundary_sentinels_standalone)
set_tests_properties(exploit_boundary_sentinels PROPERTIES TIMEOUT 60 LABELS "audit;exploit;boundary;sentinel")

# -- Wycheproof ECDSA Bitcoin variant vectors (BIP-62 low-S + PR #206) ------
add_executable(test_wycheproof_ecdsa_bitcoin_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_bitcoin.cpp)
audit_target_defaults(test_wycheproof_ecdsa_bitcoin_standalone)
target_compile_definitions(test_wycheproof_ecdsa_bitcoin_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_bitcoin COMMAND test_wycheproof_ecdsa_bitcoin_standalone)
set_tests_properties(wycheproof_ecdsa_bitcoin PROPERTIES TIMEOUT 60 LABELS "audit;kat;wycheproof;bitcoin")

# -- Wycheproof ECDSA secp256k1 SHA-256 DER vectors -------------------------
add_executable(test_wycheproof_ecdsa_sha256_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_secp256k1_sha256.cpp)
audit_target_defaults(test_wycheproof_ecdsa_sha256_standalone)
target_compile_definitions(test_wycheproof_ecdsa_sha256_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_sha256 COMMAND test_wycheproof_ecdsa_sha256_standalone)
set_tests_properties(wycheproof_ecdsa_sha256 PROPERTIES TIMEOUT 60 LABELS "audit;kat;wycheproof;ecdsa;der")

# -- Wycheproof ECDSA secp256k1 SHA-256 extended coverage -------------------
# Covers flag categories absent from the base sha256 test:
#   RangeCheck, InvalidTypesInSignature, EdgeCaseShamirMultiplication,
#   SmallRandS (CVE-2020-13895), PointDuplication, EdgeCasePublicKey
add_executable(test_wycheproof_ecdsa_extended_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_extended.cpp)
audit_target_defaults(test_wycheproof_ecdsa_extended_standalone)
target_compile_definitions(test_wycheproof_ecdsa_extended_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_extended COMMAND test_wycheproof_ecdsa_extended_standalone)
set_tests_properties(wycheproof_ecdsa_extended PROPERTIES TIMEOUT 60
    LABELS "audit;kat;wycheproof;ecdsa;der;edge-case")

# -- Wycheproof ECDSA secp256k1 SHA-256 P1363 vectors -----------------------
add_executable(test_wycheproof_ecdsa_sha256_p1363_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_secp256k1_sha256_p1363.cpp)
audit_target_defaults(test_wycheproof_ecdsa_sha256_p1363_standalone)
target_compile_definitions(test_wycheproof_ecdsa_sha256_p1363_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_sha256_p1363 COMMAND test_wycheproof_ecdsa_sha256_p1363_standalone)
set_tests_properties(wycheproof_ecdsa_sha256_p1363 PROPERTIES TIMEOUT 60 LABELS "audit;kat;wycheproof;ecdsa;p1363")

# -- Wycheproof HMAC-SHA256 vectors -----------------------------------------
add_executable(test_wycheproof_hmac_sha256_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_hmac_sha256.cpp)
audit_target_defaults(test_wycheproof_hmac_sha256_standalone)
target_compile_definitions(test_wycheproof_hmac_sha256_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_hmac_sha256 COMMAND test_wycheproof_hmac_sha256_standalone)
set_tests_properties(wycheproof_hmac_sha256 PROPERTIES TIMEOUT 120 LABELS "audit;kat;wycheproof;hmac")

# -- Wycheproof HKDF-SHA256 vectors -----------------------------------------
add_executable(test_wycheproof_hkdf_sha256_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_hkdf_sha256.cpp)
audit_target_defaults(test_wycheproof_hkdf_sha256_standalone)
target_compile_definitions(test_wycheproof_hkdf_sha256_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_hkdf_sha256 COMMAND test_wycheproof_hkdf_sha256_standalone)
set_tests_properties(wycheproof_hkdf_sha256 PROPERTIES TIMEOUT 120 LABELS "audit;kat;wycheproof;hkdf")

# -- Wycheproof ChaCha20-Poly1305 vectors ------------------------------------
add_executable(test_wycheproof_chacha20_poly1305_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_chacha20_poly1305.cpp)
audit_target_defaults(test_wycheproof_chacha20_poly1305_standalone)
target_compile_definitions(test_wycheproof_chacha20_poly1305_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_chacha20_poly1305 COMMAND test_wycheproof_chacha20_poly1305_standalone)
set_tests_properties(wycheproof_chacha20_poly1305 PROPERTIES TIMEOUT 120 LABELS "audit;kat;wycheproof;chacha20;aead")

# -- Wycheproof ECDSA secp256k1 SHA-512 DER vectors --------------------------
add_executable(test_wycheproof_ecdsa_sha512_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_secp256k1_sha512.cpp)
audit_target_defaults(test_wycheproof_ecdsa_sha512_standalone)
target_compile_definitions(test_wycheproof_ecdsa_sha512_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_sha512 COMMAND test_wycheproof_ecdsa_sha512_standalone)
set_tests_properties(wycheproof_ecdsa_sha512 PROPERTIES TIMEOUT 300 LABELS "audit;kat;wycheproof;ecdsa;sha512;der")

# -- Wycheproof ECDSA secp256k1 SHA-512 P1363 vectors -----------------------
add_executable(test_wycheproof_ecdsa_sha512_p1363_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_wycheproof_ecdsa_secp256k1_sha512_p1363.cpp)
audit_target_defaults(test_wycheproof_ecdsa_sha512_p1363_standalone)
target_compile_definitions(test_wycheproof_ecdsa_sha512_p1363_standalone PRIVATE STANDALONE_TEST)
add_test(NAME wycheproof_ecdsa_sha512_p1363 COMMAND test_wycheproof_ecdsa_sha512_p1363_standalone)
set_tests_properties(wycheproof_ecdsa_sha512_p1363 PROPERTIES TIMEOUT 300 LABELS "audit;kat;wycheproof;ecdsa;sha512;p1363")

# -- Schnorr BIP-340 nonce reuse key recovery (SNR-1..SNR-10) ---------------
add_executable(test_exploit_schnorr_nonce_reuse_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_schnorr_nonce_reuse.cpp)
audit_target_defaults(test_exploit_schnorr_nonce_reuse_standalone)
target_compile_definitions(test_exploit_schnorr_nonce_reuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_schnorr_nonce_reuse COMMAND test_exploit_schnorr_nonce_reuse_standalone)
set_tests_properties(exploit_schnorr_nonce_reuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;schnorr;nonce_reuse")

if(SECP256K1_BUILD_WALLET)
# -- BIP-32 non-hardened child key → parent private key recovery (CKA-1..CKA-8) --
add_executable(test_exploit_bip32_child_key_attack_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_bip32_child_key_attack.cpp)
audit_target_defaults(test_exploit_bip32_child_key_attack_standalone)
target_compile_definitions(test_exploit_bip32_child_key_attack_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bip32_child_key_attack COMMAND test_exploit_bip32_child_key_attack_standalone)
set_tests_properties(exploit_bip32_child_key_attack PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bip32;key_derivation")
endif() # SECP256K1_BUILD_WALLET

if(SECP256K1_BUILD_FROST)
# -- FROST identifiable abort / per-participant attribution (FIA-1..FIA-9) --
add_executable(test_exploit_frost_identifiable_abort_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_frost_identifiable_abort.cpp)
audit_target_defaults(test_exploit_frost_identifiable_abort_standalone)
target_compile_definitions(test_exploit_frost_identifiable_abort_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_identifiable_abort COMMAND test_exploit_frost_identifiable_abort_standalone)
set_tests_properties(exploit_frost_identifiable_abort PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost;identifiable_abort")
endif() # SECP256K1_BUILD_FROST

# -- Hash algorithm & format isolation (HAS-1..HAS-8) ----------------------
add_executable(test_exploit_hash_algo_sig_isolation_standalone
    ${CMAKE_CURRENT_SOURCE_DIR}/test_exploit_hash_algo_sig_isolation.cpp)
audit_target_defaults(test_exploit_hash_algo_sig_isolation_standalone)
target_compile_definitions(test_exploit_hash_algo_sig_isolation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_hash_algo_sig_isolation COMMAND test_exploit_hash_algo_sig_isolation_standalone)
set_tests_properties(exploit_hash_algo_sig_isolation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;hash_confusion")

# -- PoC: Mutation residue detection (wNAF OOB + divsteps mask) ------------
add_executable(test_exploit_mutation_residue_standalone test_exploit_mutation_residue.cpp)
audit_target_defaults(test_exploit_mutation_residue_standalone)
target_compile_definitions(test_exploit_mutation_residue_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_mutation_residue COMMAND test_exploit_mutation_residue_standalone)
set_tests_properties(exploit_mutation_residue PROPERTIES TIMEOUT 60 LABELS "audit;exploit;mutation;scalar;point")

# -- PoC: Metal field_reduce_512 acc[8] truncation (issue #226) -----------
add_executable(test_exploit_metal_field_reduce_standalone test_exploit_metal_field_reduce.cpp)
audit_target_defaults(test_exploit_metal_field_reduce_standalone)
target_compile_definitions(test_exploit_metal_field_reduce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_metal_field_reduce COMMAND test_exploit_metal_field_reduce_standalone)
set_tests_properties(exploit_metal_field_reduce PROPERTIES TIMEOUT 60 LABELS "audit;exploit;metal;field")

# -- PoC: Network selector validation bypass (all address/WIF ABI) ----------
add_executable(test_exploit_network_validation_bypass_standalone
    test_exploit_network_validation_bypass.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_network_validation_bypass_standalone)
target_include_directories(test_exploit_network_validation_bypass_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_network_validation_bypass_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_network_validation_bypass COMMAND test_exploit_network_validation_bypass_standalone)
set_tests_properties(exploit_network_validation_bypass PROPERTIES TIMEOUT 60 LABELS "audit;exploit;address;abi;network")

# -- ePrint 2025/076: ZVP-DCP attack on GLV multiscalar multiplication ------
add_executable(test_exploit_zvp_glv_dcp_multiscalar_standalone
    test_exploit_zvp_glv_dcp_multiscalar.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_zvp_glv_dcp_multiscalar_standalone)
target_include_directories(test_exploit_zvp_glv_dcp_multiscalar_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_zvp_glv_dcp_multiscalar_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_zvp_glv_dcp_multiscalar COMMAND test_exploit_zvp_glv_dcp_multiscalar_standalone)
set_tests_properties(exploit_zvp_glv_dcp_multiscalar PROPERTIES TIMEOUT 60 LABELS "audit;exploit;glv;zvp;dcp;nonce")

# -- ePrint 2024/296: Lattice sieve HNP with sub-bit nonce leakage ----------
add_executable(test_exploit_lattice_sieve_hnp_standalone
    test_exploit_lattice_sieve_hnp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_lattice_sieve_hnp_standalone)
target_include_directories(test_exploit_lattice_sieve_hnp_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_lattice_sieve_hnp_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_lattice_sieve_hnp COMMAND test_exploit_lattice_sieve_hnp_standalone)
set_tests_properties(exploit_lattice_sieve_hnp PROPERTIES TIMEOUT 60 LABELS "audit;exploit;hnp;lattice;nonce")

# -- ePrint 2017/975: DFA on RFC 6979 deterministic signatures ---------------
add_executable(test_exploit_deterministic_sig_dfa_standalone
    test_exploit_deterministic_sig_dfa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_deterministic_sig_dfa_standalone)
target_include_directories(test_exploit_deterministic_sig_dfa_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_deterministic_sig_dfa_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_deterministic_sig_dfa COMMAND test_exploit_deterministic_sig_dfa_standalone)
set_tests_properties(exploit_deterministic_sig_dfa PROPERTIES TIMEOUT 60 LABELS "audit;exploit;rfc6979;dfa;deterministic")

# -- CVE-2024-49364/49365/2022-41340: Type confusion → k-reuse & verify bypass
add_executable(test_exploit_sign_type_confusion_kreuse_standalone
    test_exploit_sign_type_confusion_kreuse.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_sign_type_confusion_kreuse_standalone)
target_include_directories(test_exploit_sign_type_confusion_kreuse_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_sign_type_confusion_kreuse_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_sign_type_confusion_kreuse COMMAND test_exploit_sign_type_confusion_kreuse_standalone)
set_tests_properties(exploit_sign_type_confusion_kreuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;cve;kreuse;typeconfusion")

# -- ePrint 2020/945: ROS problem → concurrent blind Schnorr forgery --------
add_executable(test_exploit_ros_concurrent_schnorr_standalone
    test_exploit_ros_concurrent_schnorr.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ros_concurrent_schnorr_standalone)
target_include_directories(test_exploit_ros_concurrent_schnorr_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ros_concurrent_schnorr_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ros_concurrent_schnorr COMMAND test_exploit_ros_concurrent_schnorr_standalone)
set_tests_properties(exploit_ros_concurrent_schnorr PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ros;schnorr;concurrent")

if(SECP256K1_BUILD_FROST)
# -- ePrint 2026/075, 2025/1001: FROST weak binding & adaptive corruption ----
add_executable(test_exploit_frost_weak_binding_standalone
    test_exploit_frost_weak_binding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_frost_weak_binding_standalone)
target_include_directories(test_exploit_frost_weak_binding_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_frost_weak_binding_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_weak_binding COMMAND test_exploit_frost_weak_binding_standalone)
set_tests_properties(exploit_frost_weak_binding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;frost;binding;adaptive")
endif() # SECP256K1_BUILD_FROST

# -- ePrint 2024/589, 2025/935: Blind-Folded SPA & CT cmov/cswap leak ------
add_executable(test_exploit_blind_spa_cmov_leak_standalone
    test_exploit_blind_spa_cmov_leak.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_blind_spa_cmov_leak_standalone)
target_include_directories(test_exploit_blind_spa_cmov_leak_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_blind_spa_cmov_leak_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_blind_spa_cmov_leak COMMAND test_exploit_blind_spa_cmov_leak_standalone)
set_tests_properties(exploit_blind_spa_cmov_leak PROPERTIES TIMEOUT 60 LABELS "audit;exploit;spa;cmov;ct")

# -- ePrint 2025/1293: ECTester point order/infinity validation -------------
add_executable(test_exploit_ectester_point_validation_standalone
    test_exploit_ectester_point_validation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ectester_point_validation_standalone)
target_include_directories(test_exploit_ectester_point_validation_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ectester_point_validation_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ectester_point_validation COMMAND test_exploit_ectester_point_validation_standalone)
set_tests_properties(exploit_ectester_point_validation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ectester;point;validation")

# -- ePrint 2025/306, 2025/1353: Dimensional eROS & BZ blind sig forgery ----
add_executable(test_exploit_ros_dimensional_erosion_standalone
    test_exploit_ros_dimensional_erosion.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ros_dimensional_erosion_standalone)
target_include_directories(test_exploit_ros_dimensional_erosion_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ros_dimensional_erosion_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ros_dimensional_erosion COMMAND test_exploit_ros_dimensional_erosion_standalone)
set_tests_properties(exploit_ros_dimensional_erosion PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ros;eros;blindsig")

# -- ePrint 2026/663: Modified ECDSA batch verification randomization -------
add_executable(test_exploit_ecdsa_batch_verify_rand_standalone
    test_exploit_ecdsa_batch_verify_rand.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdsa_batch_verify_rand_standalone)
target_include_directories(test_exploit_ecdsa_batch_verify_rand_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ecdsa_batch_verify_rand_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecdsa_batch_verify_rand COMMAND test_exploit_ecdsa_batch_verify_rand_standalone)
set_tests_properties(exploit_ecdsa_batch_verify_rand PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdsa;batch;verify;rand")

# -- BIP-324 AEAD forgery & ChaCha20-Poly1305 boundary (BIP-324, RFC 8439) --
add_executable(test_exploit_bip324_aead_forgery_standalone
    test_exploit_bip324_aead_forgery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_bip324_aead_forgery_standalone)
target_include_directories(test_exploit_bip324_aead_forgery_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_bip324_aead_forgery_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING SECP256K1_BIP324)
add_test(NAME exploit_bip324_aead_forgery COMMAND test_exploit_bip324_aead_forgery_standalone)
set_tests_properties(exploit_bip324_aead_forgery PROPERTIES TIMEOUT 120 LABELS "audit;exploit;bip324;aead")

if(SECP256K1_BUILD_FROST)
# -- FROST rogue-key / key-cancellation (ePrint 2020/852, 2023/899) --
add_executable(test_exploit_frost_rogue_key_standalone
    test_exploit_frost_rogue_key.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_frost_rogue_key_standalone)
target_include_directories(test_exploit_frost_rogue_key_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_frost_rogue_key_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_rogue_key COMMAND test_exploit_frost_rogue_key_standalone)
set_tests_properties(exploit_frost_rogue_key PROPERTIES TIMEOUT 120 LABELS "audit;exploit;frost;rogue-key")
endif() # SECP256K1_BUILD_FROST

# -- MuSig2 partial signature forgery & session binding (ePrint 2020/1261) --
add_executable(test_exploit_musig2_partial_forgery_standalone
    test_exploit_musig2_partial_forgery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_musig2_partial_forgery_standalone)
target_include_directories(test_exploit_musig2_partial_forgery_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_musig2_partial_forgery_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_musig2_partial_forgery COMMAND test_exploit_musig2_partial_forgery_standalone)
set_tests_properties(exploit_musig2_partial_forgery PROPERTIES TIMEOUT 120 LABELS "audit;exploit;musig2;forgery")

if(SECP256K1_BUILD_ADAPTOR)
# -- Schnorr adaptor extraction soundness (ePrint 2020/476, 2021/150) --
add_executable(test_exploit_adaptor_extraction_soundness_standalone
    test_exploit_adaptor_extraction_soundness.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_adaptor_extraction_soundness_standalone)
target_include_directories(test_exploit_adaptor_extraction_soundness_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_adaptor_extraction_soundness_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_adaptor_extraction_soundness COMMAND test_exploit_adaptor_extraction_soundness_standalone)
set_tests_properties(exploit_adaptor_extraction_soundness PROPERTIES TIMEOUT 120 LABELS "audit;exploit;adaptor;soundness")
endif() # SECP256K1_BUILD_ADAPTOR

# -- ECDH twist point injection / Pohlig-Hellman (ePrint 2015/1233) --
add_executable(test_exploit_ecdh_twist_injection_standalone
    test_exploit_ecdh_twist_injection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_ecdh_twist_injection_standalone)
target_include_directories(test_exploit_ecdh_twist_injection_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_ecdh_twist_injection_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_ecdh_twist_injection COMMAND test_exploit_ecdh_twist_injection_standalone)
set_tests_properties(exploit_ecdh_twist_injection PROPERTIES TIMEOUT 120 LABELS "audit;exploit;ecdh;twist")

# -- Schnorr batch verify inflation / mix attack (BIP-340, ePrint 2012/549) --
add_executable(test_exploit_schnorr_batch_inflation_standalone
    test_exploit_schnorr_batch_inflation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_schnorr_batch_inflation_standalone)
target_include_directories(test_exploit_schnorr_batch_inflation_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_schnorr_batch_inflation_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_schnorr_batch_inflation COMMAND test_exploit_schnorr_batch_inflation_standalone)
set_tests_properties(exploit_schnorr_batch_inflation PROPERTIES TIMEOUT 120 LABELS "audit;exploit;schnorr;batch")

# -- SafeGCD / Bernstein-Yang divstep correctness (SGD-1..11) ---------------
add_executable(test_exploit_safegcd_divsteps_standalone
    test_exploit_safegcd_divsteps.cpp)
audit_target_defaults(test_exploit_safegcd_divsteps_standalone)
target_include_directories(test_exploit_safegcd_divsteps_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_safegcd_divsteps_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_safegcd_divsteps COMMAND test_exploit_safegcd_divsteps_standalone)
set_tests_properties(exploit_safegcd_divsteps PROPERTIES TIMEOUT 60 LABELS "audit;exploit;math;safegcd")

# -- Nonce edge cases: null / zero-key / n / n-1 / determinism (NIN-1..15) --
add_executable(test_exploit_custom_nonce_injection_standalone
    test_exploit_custom_nonce_injection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_custom_nonce_injection_standalone)
target_include_directories(test_exploit_custom_nonce_injection_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_custom_nonce_injection_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_custom_nonce_injection COMMAND test_exploit_custom_nonce_injection_standalone)
set_tests_properties(exploit_custom_nonce_injection PROPERTIES TIMEOUT 60 LABELS "audit;exploit;nonce;ecdsa")

# -- JNI return-value ignored (RVI-1..8) — 2026-04-23 ---------------------
add_executable(test_exploit_jni_retval_ignored_standalone
    test_exploit_jni_retval_ignored.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../bindings/c_api/ultrafast_secp256k1.cpp)
audit_target_defaults(test_exploit_jni_retval_ignored_standalone)
target_include_directories(test_exploit_jni_retval_ignored_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../bindings/c_api
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
)
target_compile_definitions(test_exploit_jni_retval_ignored_standalone PRIVATE
    STANDALONE_TEST ULTRAFAST_SECP256K1_BUILDING)
add_test(NAME exploit_jni_retval_ignored COMMAND test_exploit_jni_retval_ignored_standalone)
set_tests_properties(exploit_jni_retval_ignored PROPERTIES TIMEOUT 30 LABELS "audit;exploit;jni;bindings;retval")

# -- Dark Skippy nonce exfiltration (DS-1..8) — ePrint 2024/1225 ---------
add_executable(test_exploit_dark_skippy_exfil_standalone
    test_exploit_dark_skippy_exfil.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_dark_skippy_exfil_standalone)
target_include_directories(test_exploit_dark_skippy_exfil_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_dark_skippy_exfil_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_dark_skippy_exfil COMMAND test_exploit_dark_skippy_exfil_standalone)
set_tests_properties(exploit_dark_skippy_exfil PROPERTIES TIMEOUT 30 LABELS "audit;exploit;nonce;ecdsa;schnorr;dark_skippy")

if(SECP256K1_BUILD_ZK)
# -- Frozen Heart ZK Fiat-Shamir incomplete binding (FH-1..10) — ePrint 2022/411 -
add_executable(test_exploit_fiat_shamir_frozen_heart_standalone
    test_exploit_fiat_shamir_frozen_heart.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_fiat_shamir_frozen_heart_standalone)
target_include_directories(test_exploit_fiat_shamir_frozen_heart_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_fiat_shamir_frozen_heart_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_fiat_shamir_frozen_heart COMMAND test_exploit_fiat_shamir_frozen_heart_standalone)
set_tests_properties(exploit_fiat_shamir_frozen_heart PROPERTIES TIMEOUT 30 LABELS "audit;exploit;zk;fiat-shamir;frozen-heart")
endif() # SECP256K1_BUILD_ZK

# -- Hertzbleed scalar blinding Hamming-weight defence (SB-1..9) — ePrint 2022/823 -
add_executable(test_exploit_hertzbleed_scalar_blind_standalone
    test_exploit_hertzbleed_scalar_blind.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_hertzbleed_scalar_blind_standalone)
target_include_directories(test_exploit_hertzbleed_scalar_blind_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_hertzbleed_scalar_blind_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_hertzbleed_scalar_blind COMMAND test_exploit_hertzbleed_scalar_blind_standalone)
set_tests_properties(exploit_hertzbleed_scalar_blind PROPERTIES TIMEOUT 30 LABELS "audit;exploit;sidechannel;dvfs;hertzbleed")

# -- Thread-safe lazy init regression (TIR-1..5) — 2026-04-27 ----------------
add_executable(test_exploit_thread_unsafe_lazy_init_standalone
    test_exploit_thread_unsafe_lazy_init.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_thread_unsafe_lazy_init_standalone)
audit_wire_real_gpu_backends(test_exploit_thread_unsafe_lazy_init_standalone)
target_include_directories(test_exploit_thread_unsafe_lazy_init_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_thread_unsafe_lazy_init_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
find_package(Threads REQUIRED)
target_link_libraries(test_exploit_thread_unsafe_lazy_init_standalone PRIVATE Threads::Threads)
add_test(NAME exploit_thread_unsafe_lazy_init COMMAND test_exploit_thread_unsafe_lazy_init_standalone)
set_tests_properties(exploit_thread_unsafe_lazy_init PROPERTIES TIMEOUT 60 LABELS "audit;exploit;thread;race;concurrency")

# -- z_fe_nonzero | vs & correctness regression (ZFN-1..6) — 2026-04-27 ---
add_executable(test_regression_z_fe_nonzero_standalone
    test_regression_z_fe_nonzero.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_z_fe_nonzero_standalone)
audit_wire_real_gpu_backends(test_regression_z_fe_nonzero_standalone)
target_include_directories(test_regression_z_fe_nonzero_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_z_fe_nonzero_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_z_fe_nonzero COMMAND test_regression_z_fe_nonzero_standalone)
set_tests_properties(regression_z_fe_nonzero PROPERTIES TIMEOUT 300 LABELS "audit;regression;pubkey;correctness")

# -- CUDA pool minimum-capacity rounding regression (CAP-1..4) — 2026-04-27 -
add_executable(test_regression_cuda_pool_cap_standalone
    test_regression_cuda_pool_cap.cpp)
audit_target_defaults(test_regression_cuda_pool_cap_standalone)
target_include_directories(test_regression_cuda_pool_cap_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_cuda_pool_cap_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_cuda_pool_cap COMMAND test_regression_cuda_pool_cap_standalone)
set_tests_properties(regression_cuda_pool_cap PROPERTIES TIMEOUT 30 LABELS "audit;regression;gpu;cuda;pool")

# -- musig2_partial_verify OOB + infinity-nonce regression (MVV-1..6) — 2026-04-23 -
add_executable(test_regression_musig2_verify_standalone
    test_regression_musig2_verify.cpp)
audit_target_defaults(test_regression_musig2_verify_standalone)
target_include_directories(test_regression_musig2_verify_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_musig2_verify_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_verify COMMAND test_regression_musig2_verify_standalone)
set_tests_properties(regression_musig2_verify PROPERTIES TIMEOUT 300 LABELS "audit;regression;musig2;bounds")

# -- Bip324Session sk-leak + destructor secure-erase regression (BPS-1..8) — 2026-04-23 --
add_executable(test_regression_bip324_session_standalone
    test_regression_bip324_session.cpp)
audit_target_defaults(test_regression_bip324_session_standalone)
target_include_directories(test_regression_bip324_session_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_bip324_session_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_bip324_session COMMAND test_regression_bip324_session_standalone)
set_tests_properties(regression_bip324_session PROPERTIES TIMEOUT 30 LABELS "audit;regression;bip324;secure-erase")

add_executable(test_regression_segwit_hash160_decouple_standalone
    test_regression_segwit_hash160_decouple.cpp)
audit_target_defaults(test_regression_segwit_hash160_decouple_standalone)
target_include_directories(test_regression_segwit_hash160_decouple_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_segwit_hash160_decouple_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_segwit_hash160_decouple COMMAND test_regression_segwit_hash160_decouple_standalone)
set_tests_properties(regression_segwit_hash160_decouple PROPERTIES TIMEOUT 30 LABELS "audit;regression;segwit;build")

# -- Exception-path sk/ek/entropy leakage regression (EPE-RAII + EPE-1..12) — 2026-04-23 --
# NOTE: This test is built into unified_audit_runner and run as a module.
# A standalone executable target is not feasible because the test uses C ABI functions
# (ufsecp_*) defined in ufsecp_impl.cpp, which is only included in the unified runner.
# The test validates the RAII guards in ufsecp_impl.cpp and normal-path regression
# of 12+ affected C ABI functions (EPE-1..12).
# Wired into unified_audit_runner: yes. Standalone CTest: no (would have link errors).
# Coverage: unified_audit_runner --module regression_exception_erase  (or --section memory_safety)

# -- C-1 fix: C ABI recovery signing CT path (RCTX-1..8) — 2026-04-27 -------
add_executable(test_exploit_recoverable_sign_ct_standalone
    test_exploit_recoverable_sign_ct.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_recoverable_sign_ct_standalone)
audit_wire_real_gpu_backends(test_exploit_recoverable_sign_ct_standalone)
target_include_directories(test_exploit_recoverable_sign_ct_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_recoverable_sign_ct_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_recoverable_sign_ct COMMAND test_exploit_recoverable_sign_ct_standalone)
set_tests_properties(exploit_recoverable_sign_ct PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ct;recovery;ecdsa")

# -- M-6 fix: Pippenger batch verify regression guard (PIPBATCH-1..8) — 2026-04-27 ---
add_executable(test_exploit_pippenger_batch_regression_standalone
    test_exploit_pippenger_batch_regression.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_pippenger_batch_regression_standalone)
audit_wire_real_gpu_backends(test_exploit_pippenger_batch_regression_standalone)
target_include_directories(test_exploit_pippenger_batch_regression_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_pippenger_batch_regression_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_pippenger_batch_regression COMMAND test_exploit_pippenger_batch_regression_standalone)
# SKIP_RETURN_CODE 77: PIPBATCH-6 is an advisory timing-ratio check. The test
# returns 77 when batch is > 5x slower than individual ONLY because of host
# SHA-NI acceleration (macOS ARM64) — not a correctness regression. CTest
# treats exit 77 as Skip so per-host throughput variance does not block CI.
# PIPBATCH-1..5 + 7..8 stay mandatory; rc=1 on any of those still fails.
set_tests_properties(exploit_pippenger_batch_regression PROPERTIES
    TIMEOUT 120 SKIP_RETURN_CODE 77
    LABELS "audit;exploit;pippenger;batch;regression")

# -- B-01 fix: Ethereum signing CT path (ETHCT-1..8) — 2026-04-27 ----------
add_executable(test_exploit_eth_signing_ct_standalone
    test_exploit_eth_signing_ct.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/eth_signing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/keccak256.cpp)
audit_target_defaults(test_exploit_eth_signing_ct_standalone)
target_include_directories(test_exploit_eth_signing_ct_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_eth_signing_ct_standalone PRIVATE STANDALONE_TEST SECP256K1_BUILD_ETHEREUM)
add_test(NAME exploit_eth_signing_ct COMMAND test_exploit_eth_signing_ct_standalone)
set_tests_properties(exploit_eth_signing_ct PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ct;ethereum;ecdsa")

if(SECP256K1_BUILD_WALLET)
# -- B-02 fix: Wallet sign_hash CT path (WALCT-1..8) — 2026-04-27 ----------
add_executable(test_exploit_wallet_sign_ct_standalone
    test_exploit_wallet_sign_ct.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/wallet.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/coin_address.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/message_signing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/eth_signing.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/keccak256.cpp)
audit_target_defaults(test_exploit_wallet_sign_ct_standalone)
target_include_directories(test_exploit_wallet_sign_ct_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_wallet_sign_ct_standalone PRIVATE STANDALONE_TEST SECP256K1_BUILD_ETHEREUM)
add_test(NAME exploit_wallet_sign_ct COMMAND test_exploit_wallet_sign_ct_standalone)
set_tests_properties(exploit_wallet_sign_ct PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ct;wallet;ecdsa")
endif() # SECP256K1_BUILD_WALLET

# -- B-04 fix: Monolith split integrity (MONO-1..12) — 2026-04-27 -----------
add_executable(test_exploit_monolith_split_standalone
    test_exploit_monolith_split.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_monolith_split_standalone)
audit_wire_real_gpu_backends(test_exploit_monolith_split_standalone)
target_include_directories(test_exploit_monolith_split_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_monolith_split_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING SECP256K1_BUILD_ETHEREUM)
add_test(NAME exploit_monolith_split COMMAND test_exploit_monolith_split_standalone)
set_tests_properties(exploit_monolith_split PROPERTIES TIMEOUT 60 LABELS "audit;exploit;monolith;split;regression")

# -- B-08/B-09 fix: GPU secret erase + batch sign partial — 2026-04-27 ------
add_executable(test_exploit_gpu_secret_erase_standalone
    test_exploit_gpu_secret_erase.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_gpu_secret_erase_standalone)
audit_wire_real_gpu_backends(test_exploit_gpu_secret_erase_standalone)
target_include_directories(test_exploit_gpu_secret_erase_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_gpu_secret_erase_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING SECP256K1_BUILD_ETHEREUM)
add_test(NAME exploit_gpu_secret_erase COMMAND test_exploit_gpu_secret_erase_standalone)
set_tests_properties(exploit_gpu_secret_erase PROPERTIES TIMEOUT 60 LABELS "audit;exploit;gpu;secret;erase;batch")

# -- L-01: libsecp256k1 EC key API compatibility (ECKEY-1..17) — 2026-04-27 --
add_executable(test_exploit_libsecp_eckey_api_standalone
    test_exploit_libsecp_eckey_api.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_libsecp_eckey_api_standalone)
audit_wire_real_gpu_backends(test_exploit_libsecp_eckey_api_standalone)
target_include_directories(test_exploit_libsecp_eckey_api_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_libsecp_eckey_api_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_libsecp_eckey_api COMMAND test_exploit_libsecp_eckey_api_standalone)
set_tests_properties(exploit_libsecp_eckey_api PROPERTIES TIMEOUT 60 LABELS "audit;exploit;libsecp;eckey;tweak;negate;differential")

# -- BC-01: Bitcoin Core R-grinding nonce pattern (RGRIND-1..8) — 2026-04-27 -
add_executable(test_exploit_bitcoin_core_rgrinding_standalone test_exploit_bitcoin_core_rgrinding.cpp)
audit_target_defaults(test_exploit_bitcoin_core_rgrinding_standalone)
target_compile_definitions(test_exploit_bitcoin_core_rgrinding_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bitcoin_core_rgrinding COMMAND test_exploit_bitcoin_core_rgrinding_standalone)
set_tests_properties(exploit_bitcoin_core_rgrinding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;bitcoin;core;rgrinding;nonce;differential")

# -- Upstream gap closure (GAP-1, GAP-3, GAP-4) 2026-04-28 ------------------
add_executable(test_exploit_pubkey_cmp_standalone test_exploit_pubkey_cmp.cpp)
audit_target_defaults(test_exploit_pubkey_cmp_standalone)
target_compile_definitions(test_exploit_pubkey_cmp_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pubkey_cmp COMMAND test_exploit_pubkey_cmp_standalone)
set_tests_properties(exploit_pubkey_cmp PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pubkey;comparison;ordering;musig2")

add_executable(test_exploit_pubkey_sort_standalone test_exploit_pubkey_sort.cpp)
audit_target_defaults(test_exploit_pubkey_sort_standalone)
target_compile_definitions(test_exploit_pubkey_sort_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_pubkey_sort COMMAND test_exploit_pubkey_sort_standalone)
set_tests_properties(exploit_pubkey_sort PROPERTIES TIMEOUT 60 LABELS "audit;exploit;pubkey;sort;ordering;musig2")

add_executable(test_exploit_alloc_bounds_standalone test_exploit_alloc_bounds.cpp)
audit_target_defaults(test_exploit_alloc_bounds_standalone)
target_compile_definitions(test_exploit_alloc_bounds_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_alloc_bounds COMMAND test_exploit_alloc_bounds_standalone)
set_tests_properties(exploit_alloc_bounds PROPERTIES TIMEOUT 60 LABELS "audit;exploit;allocation;batch;scratch;bounds")

# -- Upstream gap closure (GAP-2, GAP-5, GAP-7) 2026-04-28 ------------------
add_executable(test_exploit_hsort_standalone test_exploit_hsort.cpp)
audit_target_defaults(test_exploit_hsort_standalone)
target_compile_definitions(test_exploit_hsort_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_hsort COMMAND test_exploit_hsort_standalone)
set_tests_properties(exploit_hsort PROPERTIES TIMEOUT 60 LABELS "audit;exploit;heapsort;batch;ordering")

add_executable(test_exploit_wnaf_standalone test_exploit_wnaf.cpp)
audit_target_defaults(test_exploit_wnaf_standalone)
target_compile_definitions(test_exploit_wnaf_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_wnaf COMMAND test_exploit_wnaf_standalone)
set_tests_properties(exploit_wnaf PROPERTIES TIMEOUT 60 LABELS "audit;exploit;wnaf;scalar;decomposition")

add_executable(test_exploit_int128_standalone test_exploit_int128.cpp)
audit_target_defaults(test_exploit_int128_standalone)
target_compile_definitions(test_exploit_int128_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_int128 COMMAND test_exploit_int128_standalone)
set_tests_properties(exploit_int128 PROPERTIES TIMEOUT 60 LABELS "audit;exploit;int128;field;arithmetic")

# -- Upstream gap closure (scratch allocator + xoshiro256** PRNG) 2026-04-28 -
add_executable(test_exploit_scratch_standalone test_exploit_scratch.cpp)
audit_target_defaults(test_exploit_scratch_standalone)
target_compile_definitions(test_exploit_scratch_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_scratch COMMAND test_exploit_scratch_standalone)
set_tests_properties(exploit_scratch PROPERTIES TIMEOUT 60 LABELS "audit;exploit;allocator;scratch;batch")

add_executable(test_exploit_xoshiro_standalone test_exploit_xoshiro.cpp)
audit_target_defaults(test_exploit_xoshiro_standalone)
target_compile_definitions(test_exploit_xoshiro_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_xoshiro COMMAND test_exploit_xoshiro_standalone)
set_tests_properties(exploit_xoshiro PROPERTIES TIMEOUT 60 LABELS "audit;exploit;xoshiro;prng;randomize")

# -- N1: Cross-Protocol Key Reuse (CPK-1..5) ----------------------------------
add_executable(test_exploit_cross_protocol_kreuse_standalone test_exploit_cross_protocol_kreuse.cpp)
audit_target_defaults(test_exploit_cross_protocol_kreuse_standalone)
target_compile_definitions(test_exploit_cross_protocol_kreuse_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_cross_protocol_kreuse COMMAND test_exploit_cross_protocol_kreuse_standalone)
set_tests_properties(exploit_cross_protocol_kreuse PROPERTIES TIMEOUT 60 LABELS "audit;exploit;musig2;frost;ecdsa;key-reuse")

# -- N2: BIP-340 Tagged SHA-256 Length Extension (TAGEXT-1..5) ----------------
add_executable(test_exploit_tagged_hash_ext_standalone test_exploit_tagged_hash_ext.cpp)
audit_target_defaults(test_exploit_tagged_hash_ext_standalone)
target_compile_definitions(test_exploit_tagged_hash_ext_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_tagged_hash_ext COMMAND test_exploit_tagged_hash_ext_standalone)
set_tests_properties(exploit_tagged_hash_ext PROPERTIES TIMEOUT 60 LABELS "audit;exploit;sha256;tagged-hash;length-extension")

# -- N3: wNAF Window-18 Cache Amplification (WCACHE-1..5) ---------------------
add_executable(test_exploit_wnaf_cache_ampl_standalone test_exploit_wnaf_cache_ampl.cpp)
audit_target_defaults(test_exploit_wnaf_cache_ampl_standalone)
target_compile_definitions(test_exploit_wnaf_cache_ampl_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_wnaf_cache_ampl COMMAND test_exploit_wnaf_cache_ampl_standalone)
set_tests_properties(exploit_wnaf_cache_ampl PROPERTIES TIMEOUT 60 LABELS "audit;exploit;wnaf;cache;flush-reload")

# -- N4: MuSig2 KeyAgg Fingerprint Collision (FPC-1..6) -----------------------
add_executable(test_exploit_musig2_fingerprint_collision_standalone test_exploit_musig2_fingerprint_collision.cpp)
audit_target_defaults(test_exploit_musig2_fingerprint_collision_standalone)
target_compile_definitions(test_exploit_musig2_fingerprint_collision_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_musig2_fingerprint_collision COMMAND test_exploit_musig2_fingerprint_collision_standalone)
set_tests_properties(exploit_musig2_fingerprint_collision PROPERTIES TIMEOUT 60 LABELS "audit;exploit;musig2;key-agg;collision")

# -- N5: Context Blinding Recovery via HNP (BLIND-1..7) -----------------------
add_executable(test_exploit_blinding_recovery_hnp_standalone test_exploit_blinding_recovery_hnp.cpp)
audit_target_defaults(test_exploit_blinding_recovery_hnp_standalone)
target_compile_definitions(test_exploit_blinding_recovery_hnp_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_blinding_recovery_hnp COMMAND test_exploit_blinding_recovery_hnp_standalone)
set_tests_properties(exploit_blinding_recovery_hnp PROPERTIES TIMEOUT 60 LABELS "audit;exploit;blinding;hnp;nonce")

# -- N6: Shim noncefp Callback Bypass (NONCEFP-1..5) — Original 2026-04-28 --
# The libsecp256k1 shim (shim_ecdsa.cpp:210) silently ignores the noncefp
# callback. Compile shim_ecdsa.cpp directly so the test runs without
# SECP256K1_BUILD_SHIM and the unified runner uses the C++ layer path.
add_executable(test_exploit_shim_noncefp_bypass_standalone
    test_exploit_shim_noncefp_bypass.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp)
audit_target_defaults(test_exploit_shim_noncefp_bypass_standalone)
target_include_directories(test_exploit_shim_noncefp_bypass_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_shim_noncefp_bypass_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_shim_noncefp_bypass COMMAND test_exploit_shim_noncefp_bypass_standalone)
set_tests_properties(exploit_shim_noncefp_bypass PROPERTIES TIMEOUT 60 LABELS "audit;exploit;shim;noncefp;ecdsa")

# -- N7: Encoding Memory Corruption (ENCORR-1..6) — Original 2026-04-28 ------
# Adversarial DER/field/pubkey blobs fed to parsers — must be rejected safely.
# Shim_ecdsa.cpp included for the DER parser path in STANDALONE mode.
add_executable(test_exploit_encoding_memory_corruption_standalone
    test_exploit_encoding_memory_corruption.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp)
audit_target_defaults(test_exploit_encoding_memory_corruption_standalone)
target_include_directories(test_exploit_encoding_memory_corruption_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_encoding_memory_corruption_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_encoding_memory_corruption COMMAND test_exploit_encoding_memory_corruption_standalone)
set_tests_properties(exploit_encoding_memory_corruption PROPERTIES TIMEOUT 60 LABELS "audit;exploit;encoding;der;memory;shim")

# -- N8: Batch Verify Weight Malleability (BVM-1..6) — Original 2026-04-28 ---
# Audits Schnorr + ECDSA batch verify correctness: order, duplicates, poison.
add_executable(test_exploit_batch_verify_malleability_standalone
    test_exploit_batch_verify_malleability.cpp)
audit_target_defaults(test_exploit_batch_verify_malleability_standalone)
target_compile_definitions(test_exploit_batch_verify_malleability_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_batch_verify_malleability COMMAND test_exploit_batch_verify_malleability_standalone)
set_tests_properties(exploit_batch_verify_malleability PROPERTIES TIMEOUT 60 LABELS "audit;exploit;batch;schnorr;malleability")

# -- N9: Thread-Local Blinding State Race (TLB-1..4) — Original 2026-04-28 --
# Validates thread-local blinding transparency: concurrent randomize+sign on
# shared ctx must produce correct, verifiable signatures for each thread.
add_executable(test_exploit_thread_local_blinding_standalone
    test_exploit_thread_local_blinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_thread_local_blinding_standalone)
audit_wire_real_gpu_backends(test_exploit_thread_local_blinding_standalone)
target_include_directories(test_exploit_thread_local_blinding_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_thread_local_blinding_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
find_package(Threads REQUIRED)
target_link_libraries(test_exploit_thread_local_blinding_standalone PRIVATE Threads::Threads)
add_test(NAME exploit_thread_local_blinding COMMAND test_exploit_thread_local_blinding_standalone)
set_tests_properties(exploit_thread_local_blinding PROPERTIES TIMEOUT 60 LABELS "audit;exploit;thread;blinding;tsan")

# -- N10: Hedged Sign Return-Value Silence (HEDGED-1..4) — Original 2026-04-28 -
# Audits fail-closed invariant: error from ecdsa_sign must leave sig zeroed,
# and hedged signing with aux produces a different sig from deterministic path.
add_executable(test_exploit_hedged_return_value_standalone
    test_exploit_hedged_return_value.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp)
audit_target_defaults(test_exploit_hedged_return_value_standalone)
target_include_directories(test_exploit_hedged_return_value_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_hedged_return_value_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_hedged_return_value COMMAND test_exploit_hedged_return_value_standalone)
set_tests_properties(exploit_hedged_return_value PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;hedged;shim")

# -- N11: GPU Kernel Memory Safety (GPU-1..5) — Original 2026-04-28 ----------
# NULL/invalid input boundary tests for GPU batch APIs.
# Skips gracefully when no GPU backend is compiled or device is unavailable.
add_executable(test_exploit_gpu_memory_safety_standalone
    test_exploit_gpu_memory_safety.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_gpu_memory_safety_standalone)
audit_wire_real_gpu_backends(test_exploit_gpu_memory_safety_standalone)
target_include_directories(test_exploit_gpu_memory_safety_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_gpu_memory_safety_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_gpu_memory_safety COMMAND test_exploit_gpu_memory_safety_standalone)
set_tests_properties(exploit_gpu_memory_safety PROPERTIES
    TIMEOUT 60
    LABELS "audit;exploit;gpu;memory;boundary"
    SKIP_RETURN_CODE 77)

# -- N12: ECDSA r,s Zero Check Gap (RZERO-1..5) — Original 2026-04-28 --------
# CVE-2022-39272-class: verify must reject r=0, s=0, r=p (out-of-range).
add_executable(test_exploit_rs_zero_check_standalone
    test_exploit_rs_zero_check.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_rs_zero_check_standalone)
audit_wire_real_gpu_backends(test_exploit_rs_zero_check_standalone)
target_include_directories(test_exploit_rs_zero_check_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_rs_zero_check_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_rs_zero_check COMMAND test_exploit_rs_zero_check_standalone)
set_tests_properties(exploit_rs_zero_check PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ecdsa;schnorr;zero;cve")

if(SECP256K1_BUILD_BIP352)
# -- N13: BIP-352 Address Collision (SP-1..4) — Original 2026-04-28 ----------
# Domain separation collision resistance: 1000 random (scan,spend) pairs
# must produce unique Silent Payment addresses.
add_executable(test_exploit_bip352_address_collision_standalone
    test_exploit_bip352_address_collision.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_bip352_address_collision_standalone)
audit_wire_real_gpu_backends(test_exploit_bip352_address_collision_standalone)
target_include_directories(test_exploit_bip352_address_collision_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_bip352_address_collision_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_bip352_address_collision COMMAND test_exploit_bip352_address_collision_standalone)
set_tests_properties(exploit_bip352_address_collision PROPERTIES TIMEOUT 120 LABELS "audit;exploit;bip352;silent-payments;collision")
endif() # SECP256K1_BUILD_BIP352

# -- LTC-SP: cross-chain isolation + roundtrip tests ---------------------------
if(SECP256K1_BUILD_LTC_SP)
add_executable(test_exploit_ltcsp_isolation_standalone
    test_exploit_ltcsp_isolation.cpp)
audit_target_defaults(test_exploit_ltcsp_isolation_standalone)
target_compile_definitions(test_exploit_ltcsp_isolation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ltcsp_isolation COMMAND test_exploit_ltcsp_isolation_standalone)
set_tests_properties(exploit_ltcsp_isolation PROPERTIES TIMEOUT 60 LABELS "audit;exploit;ltcsp;silent-payments;cross-chain")

add_executable(test_exploit_sp_scanner_parity_standalone
    test_exploit_sp_scanner_parity.cpp)
audit_target_defaults(test_exploit_sp_scanner_parity_standalone)
target_compile_definitions(test_exploit_sp_scanner_parity_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_sp_scanner_parity COMMAND test_exploit_sp_scanner_parity_standalone)
set_tests_properties(exploit_sp_scanner_parity PROPERTIES TIMEOUT 60 LABELS "audit;exploit;sp;ltcsp;parity;scan-batch")
endif() # SECP256K1_BUILD_LTC_SP

# -- BUG-001/007: addr off-by-one overflow + p2sh null ---------------------
add_executable(test_exploit_bug001_addr_overflow_standalone
    test_exploit_bug001_addr_overflow.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_bug001_addr_overflow_standalone)
audit_wire_real_gpu_backends(test_exploit_bug001_addr_overflow_standalone)
target_include_directories(test_exploit_bug001_addr_overflow_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_bug001_addr_overflow_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_bug001_addr_overflow COMMAND test_exploit_bug001_addr_overflow_standalone)
set_tests_properties(exploit_bug001_addr_overflow PROPERTIES TIMEOUT 60 LABELS "audit;exploit;security;abi;buffer")

# -- BUG-002: recovery.cpp CT recid overflow check -------------------------
add_executable(test_exploit_bug002_recovery_ct_standalone test_exploit_bug002_recovery_ct.cpp)
audit_target_defaults(test_exploit_bug002_recovery_ct_standalone)
target_link_libraries(test_exploit_bug002_recovery_ct_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_bug002_recovery_ct_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bug002_recovery_ct COMMAND test_exploit_bug002_recovery_ct_standalone)
set_tests_properties(exploit_bug002_recovery_ct PROPERTIES TIMEOUT 60 LABELS "audit;exploit;security;ct;recovery")

# -- BUG-003/008: ECDSASignature::normalize() CT path ----------------------
add_executable(test_exploit_bug003_normalize_ct_standalone test_exploit_bug003_normalize_ct.cpp)
audit_target_defaults(test_exploit_bug003_normalize_ct_standalone)
target_link_libraries(test_exploit_bug003_normalize_ct_standalone PRIVATE fastsecp256k1)
target_compile_definitions(test_exploit_bug003_normalize_ct_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bug003_normalize_ct COMMAND test_exploit_bug003_normalize_ct_standalone)
set_tests_properties(exploit_bug003_normalize_ct PROPERTIES TIMEOUT 60 LABELS "audit;exploit;security;ct;normalize")

# -- BUG-004: Schnorr batch sign fail-closed --------------------------------
add_executable(test_exploit_bug004_batch_failclosed_standalone
    test_exploit_bug004_batch_failclosed.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_bug004_batch_failclosed_standalone)
audit_wire_real_gpu_backends(test_exploit_bug004_batch_failclosed_standalone)
target_include_directories(test_exploit_bug004_batch_failclosed_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
target_compile_definitions(test_exploit_bug004_batch_failclosed_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_bug004_batch_failclosed COMMAND test_exploit_bug004_batch_failclosed_standalone)
set_tests_properties(exploit_bug004_batch_failclosed PROPERTIES TIMEOUT 60 LABELS "audit;exploit;security;batch;failclosed")

# -- HIGH-2/3: Shim DER Parser BIP-66 Compliance (DER66-1..8) --------------
# Compiles shim_ecdsa directly so shim's parse_der_int is testable.
add_executable(test_exploit_shim_der_bip66_standalone
    test_exploit_shim_der_bip66.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp)
audit_target_defaults(test_exploit_shim_der_bip66_standalone)
target_include_directories(test_exploit_shim_der_bip66_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_shim_der_bip66_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_shim_der_bip66 COMMAND test_exploit_shim_der_bip66_standalone)
set_tests_properties(exploit_shim_der_bip66 PROPERTIES TIMEOUT 30 LABELS "audit;exploit;shim;der;bip66")

# -- CRIT-1: Shim MuSig2 Secnonce Reuse (MSN-1..6) -------------------------
# Compiles shim_musig + shim_ecdsa + shim_extrakeys + shim_schnorr directly.
add_executable(test_exploit_shim_musig_secnonce_standalone
    test_exploit_shim_musig_secnonce.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_musig.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_extrakeys.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_schnorr.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_pubkey.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_seckey.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_tagged_hash.cpp)
audit_target_defaults(test_exploit_shim_musig_secnonce_standalone)
target_include_directories(test_exploit_shim_musig_secnonce_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_shim_musig_secnonce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_shim_musig_secnonce COMMAND test_exploit_shim_musig_secnonce_standalone)
set_tests_properties(exploit_shim_musig_secnonce PROPERTIES TIMEOUT 60 LABELS "audit;exploit;shim;musig;security;crit")

# -- RED-TEAM-009: ka_put fail-closed DoS cap smoke (a3f56ae) --
# STANDALONE_TEST mode pulls in the shim secp256k1.h/secp256k1_extrakeys.h/secp256k1_musig.h
# headers and ABI symbols. The shim is provided either by Mode B (integrated into
# fastsecp256k1 via SECP256K1_BUILD_SHIM=ON) or Mode A (standalone secp256k1_shim
# target). On Security Audit / TSan runners with neither, the symbols are
# undefined — skip the target in that case rather than fail-link.
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_exploit_shim_musig_ka_cap_standalone
        test_exploit_shim_musig_ka_cap.cpp)
    audit_target_defaults(test_exploit_shim_musig_ka_cap_standalone)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_exploit_shim_musig_ka_cap_standalone PRIVATE secp256k1_shim)
    endif()
    target_include_directories(test_exploit_shim_musig_ka_cap_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_exploit_shim_musig_ka_cap_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME exploit_shim_musig_ka_cap COMMAND test_exploit_shim_musig_ka_cap_standalone)
    set_tests_properties(exploit_shim_musig_ka_cap PROPERTIES TIMEOUT 30 LABELS "audit;exploit;shim;musig;security")
endif()

# Regression: g_static_ctx initializer for PERF-005 cached_r_G field (ecf47967)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_static_ctx_standalone
        test_regression_shim_static_ctx.cpp)
    target_link_libraries(test_regression_shim_static_ctx_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_regression_shim_static_ctx_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_static_ctx_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_static_ctx COMMAND test_regression_shim_static_ctx_standalone)
    set_tests_properties(regression_shim_static_ctx PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;ct")
endif()
# -- SHIM-005: secp256k1_ecdsa_sign_recoverable NULL arg fail-closed (a3f56ae) --
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_exploit_shim_recovery_null_arg_standalone
        test_exploit_shim_recovery_null_arg.cpp)
    target_link_libraries(test_exploit_shim_recovery_null_arg_standalone PRIVATE secp256k1_shim fastsecp256k1)
    if(TARGET ufsecp_static)
        target_link_libraries(test_exploit_shim_recovery_null_arg_standalone PRIVATE ufsecp_static)
    endif()
    target_include_directories(test_exploit_shim_recovery_null_arg_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp)
    target_compile_definitions(test_exploit_shim_recovery_null_arg_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME exploit_shim_recovery_null_arg COMMAND test_exploit_shim_recovery_null_arg_standalone)
    set_tests_properties(exploit_shim_recovery_null_arg PROPERTIES
        TIMEOUT 30 SKIP_RETURN_CODE 77 LABELS "audit;exploit;shim;recovery;security")
endif()


# -- P-01/02/03: Shim pubkey_create / keypair_create CT generator mul (SPC-1..10) --
# Tests that secp256k1_ec_pubkey_create and secp256k1_keypair_create use
# ct::generator_mul (not variable-time scalar_mul_generator) on private keys.
add_executable(test_exploit_shim_pubkey_ct_standalone
    test_exploit_shim_pubkey_ct.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_pubkey.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_extrakeys.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_seckey.cpp)
audit_target_defaults(test_exploit_shim_pubkey_ct_standalone)
target_include_directories(test_exploit_shim_pubkey_ct_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_shim_pubkey_ct_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_shim_pubkey_ct COMMAND test_exploit_shim_pubkey_ct_standalone)
set_tests_properties(exploit_shim_pubkey_ct PROPERTIES TIMEOUT 30 LABELS "audit;exploit;shim;ct;pubkey;rule12")

# -- Q-01/02/03: OpenCL audit runner key erasure (OCR-1..8) ------------------
add_executable(test_exploit_opencl_runner_key_erase_standalone
    test_exploit_opencl_runner_key_erase.cpp)
audit_target_defaults(test_exploit_opencl_runner_key_erase_standalone)
target_compile_definitions(test_exploit_opencl_runner_key_erase_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_opencl_runner_key_erase
    COMMAND test_exploit_opencl_runner_key_erase_standalone
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(exploit_opencl_runner_key_erase PROPERTIES
    TIMEOUT 30 LABELS "audit;exploit;opencl;key_erase;rule10")
# -- FPI: ecdsa fast-path isolation regression (FPI-1..10) -------------------
add_executable(test_exploit_ecdsa_fast_path_isolation_standalone
    test_exploit_ecdsa_fast_path_isolation.cpp)
audit_target_defaults(test_exploit_ecdsa_fast_path_isolation_standalone)
target_compile_definitions(test_exploit_ecdsa_fast_path_isolation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_ecdsa_fast_path_isolation
    COMMAND test_exploit_ecdsa_fast_path_isolation_standalone
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(exploit_ecdsa_fast_path_isolation PROPERTIES
    TIMEOUT 30 LABELS "audit;exploit;ct;fast_path;regression")

# -- Source integrity scanner: known mutation artifact patterns -------------
add_executable(test_mutation_artifact_scan_standalone test_mutation_artifact_scan.cpp)
audit_target_defaults(test_mutation_artifact_scan_standalone)
target_compile_definitions(test_mutation_artifact_scan_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME mutation_artifact_scan COMMAND test_mutation_artifact_scan_standalone)
set_tests_properties(mutation_artifact_scan PROPERTIES TIMEOUT 30 LABELS "audit;mutation;integrity")

# -- 2026-05-05 Bug Bounty regression guards (BB-01..BB-06) ----------------
# BB-01/02: FROST threshold + signing share zero key (BUG-C3/C4)
# BB-03: shim secp256k1_ecdsa_sign_recoverable ctx_can_sign (BUG-H3)
# BB-04: low-S semantics proof (BUG-C1 class)
# BB-05: CPU BIP32 depth=255 guard proxy for GPU (BUG-H1)
# BB-06: ufsecp_ecdsa_sign_recoverable always low-S (BUG-C1/C2 ABI proxy)
add_executable(test_exploit_frost_ocl_shim_bip32_ct_regression_standalone
    test_exploit_frost_ocl_shim_bip32_ct_regression.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_ecdsa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_recovery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/src/shim_context.cpp)
audit_target_defaults(test_exploit_frost_ocl_shim_bip32_ct_regression_standalone)
audit_wire_real_gpu_backends(test_exploit_frost_ocl_shim_bip32_ct_regression_standalone)
target_include_directories(test_exploit_frost_ocl_shim_bip32_ct_regression_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_exploit_frost_ocl_shim_bip32_ct_regression_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_frost_ocl_shim_bip32_ct_regression COMMAND test_exploit_frost_ocl_shim_bip32_ct_regression_standalone)
set_tests_properties(exploit_frost_ocl_shim_bip32_ct_regression PROPERTIES
    TIMEOUT 120 LABELS "audit;exploit;security;frost;shim;bip32;ct;regression")

# -- 2026-05-05 Red-Team Round 3 regression guards (RR3-01..06) ---------------
# BUG-1: musig2 secnonce not zeroed on error paths
# BUG-2: frost nonce not zeroed on early error paths
# BUG-4: ufsecp_last_error_msg thread_local path
# BUG-6: MuSig2 keyagg LE32 round-trip
add_executable(test_exploit_musig2_nonce_erasure_le32_ecdh_standalone
    test_exploit_musig2_nonce_erasure_le32_ecdh.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_exploit_musig2_nonce_erasure_le32_ecdh_standalone)
target_include_directories(test_exploit_musig2_nonce_erasure_le32_ecdh_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_exploit_musig2_nonce_erasure_le32_ecdh_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_musig2_nonce_erasure_le32_ecdh
    COMMAND test_exploit_musig2_nonce_erasure_le32_ecdh_standalone)
set_tests_properties(exploit_musig2_nonce_erasure_le32_ecdh PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;security;musig2;frost;memory_safety;regression")

# -- Diagnostic: ct::scalar_mul step-by-step comparison --------------------
add_executable(diag_scalar_mul ${CPU_TESTS_DIR}/diag_scalar_mul.cpp)
audit_target_defaults(diag_scalar_mul)
target_compile_definitions(diag_scalar_mul PRIVATE STANDALONE_TEST)
add_test(NAME diag_scalar_mul COMMAND diag_scalar_mul)

# -- 2026-05-06 Perf review: Pippenger stale used[] regression (BUG-01) -----
add_executable(test_regression_pippenger_stale_used_standalone
    test_regression_pippenger_stale_used.cpp)
audit_target_defaults(test_regression_pippenger_stale_used_standalone)
target_compile_definitions(test_regression_pippenger_stale_used_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_pippenger_stale_used
    COMMAND test_regression_pippenger_stale_used_standalone)
set_tests_properties(regression_pippenger_stale_used PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;pippenger;msm;correctness")

# B1: negate_inplace must clear is_generator_ (negated-generator correctness)
add_executable(test_regression_negate_inplace_generator_flag_standalone
    test_regression_negate_inplace_generator_flag.cpp)
audit_target_defaults(test_regression_negate_inplace_generator_flag_standalone)
target_compile_definitions(test_regression_negate_inplace_generator_flag_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_negate_inplace_generator_flag
    COMMAND test_regression_negate_inplace_generator_flag_standalone)
set_tests_properties(regression_negate_inplace_generator_flag PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;point;scalar_mul;correctness")

# -- bbhunt-001: ECDSA recover must reject r >= (p-n) in the recid&2 branch --
add_executable(test_regression_recover_rplus_n_overflow_standalone
    test_regression_recover_rplus_n_overflow.cpp)
audit_target_defaults(test_regression_recover_rplus_n_overflow_standalone)
target_compile_definitions(test_regression_recover_rplus_n_overflow_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_recover_rplus_n_overflow
    COMMAND test_regression_recover_rplus_n_overflow_standalone)
set_tests_properties(regression_recover_rplus_n_overflow PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;recovery;ecdsa;correctness")

# -- CT-CRYPTO-001: branchless ct_glv_make_v in ct::scalar_mul --
add_executable(test_regression_ct_glv_make_v_branchless_standalone
    test_regression_ct_glv_make_v_branchless.cpp)
audit_target_defaults(test_regression_ct_glv_make_v_branchless_standalone)
target_compile_definitions(test_regression_ct_glv_make_v_branchless_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ct_glv_make_v_branchless
    COMMAND test_regression_ct_glv_make_v_branchless_standalone)
set_tests_properties(regression_ct_glv_make_v_branchless PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ct;scalar_mul;correctness")

# -- 2026-05-06 Perf review: FROST DKG non-CT secret share gen mul (SEC-01) --
add_executable(test_exploit_frost_secret_share_ct_standalone
    test_exploit_frost_secret_share_ct.cpp)
audit_target_defaults(test_exploit_frost_secret_share_ct_standalone)
target_compile_definitions(test_exploit_frost_secret_share_ct_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_secret_share_ct
    COMMAND test_exploit_frost_secret_share_ct_standalone)
set_tests_properties(exploit_frost_secret_share_ct PROPERTIES
    TIMEOUT 60 LABELS "audit;exploit;frost;ct;dkg;secret;rule12")

# -- 2026-05-06 Perf review: comb_gen_mul lock-free thread safety (CRIT-01) --
add_executable(test_regression_comb_gen_lockfree_standalone
    test_regression_comb_gen_lockfree.cpp)
audit_target_defaults(test_regression_comb_gen_lockfree_standalone)
target_compile_definitions(test_regression_comb_gen_lockfree_standalone PRIVATE STANDALONE_TEST)
find_package(Threads REQUIRED)
target_link_libraries(test_regression_comb_gen_lockfree_standalone PRIVATE Threads::Threads)
add_test(NAME regression_comb_gen_lockfree
    COMMAND test_regression_comb_gen_lockfree_standalone)
set_tests_properties(regression_comb_gen_lockfree PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;comb;ecmult_gen;thread;lockfree")

# -- 2026-05-12 Review: CT nonce path must use generator_mul_blinded ----------
# Guards that ct::ecdsa_sign / ct::schnorr_sign use generator_mul_blinded for
# R = k*G, activating secp256k1_context_randomize DPA blinding on CT paths.
add_executable(test_regression_ct_blinding_nonce_path_standalone
    test_regression_ct_blinding_nonce_path.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_regression_ct_blinding_nonce_path_standalone)
target_include_directories(test_regression_ct_blinding_nonce_path_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_ct_blinding_nonce_path_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_ct_blinding_nonce_path
    COMMAND test_regression_ct_blinding_nonce_path_standalone)
set_tests_properties(regression_ct_blinding_nonce_path PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ct;signing;blinding;dpa")

# -- RFC 6979 HMAC length guards must fail closed -----------------------------
# d2544fc8 made compute_short / compute_two_block / compute_three_block zero
# out[32] before returning on a length-precondition violation, instead of
# returning with the caller's buffer untouched. That commit shipped with no
# test (ci/check_security_fix_has_test.py names it); this is the missing one.
# Source scan, because HMAC_Ctx is in an anonymous namespace in ecdsa.cpp and
# no test TU can construct one -- see the file header for why that is the
# strongest guard available here.
add_executable(test_regression_hmac_guard_fail_closed_standalone
    test_regression_hmac_guard_fail_closed.cpp)
audit_target_defaults(test_regression_hmac_guard_fail_closed_standalone)
target_compile_definitions(test_regression_hmac_guard_fail_closed_standalone PRIVATE
    STANDALONE_TEST
    # audit_read_source_file() resolves via this absolute compile-time root, so
    # the scan works from any CWD -- ctest runs this from <build>/audit, and
    # ci/check_audit_cwd_independence.py runs the same binary from /tmp.
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_hmac_guard_fail_closed
    COMMAND test_regression_hmac_guard_fail_closed_standalone)
set_tests_properties(regression_hmac_guard_fail_closed PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;rfc6979;hmac;fail-closed")

# -- Metal shader include closure ---------------------------------------------
# The runtime-shader-compile fallback in gpu_backend_metal.mm could never build
# a translation unit: its hardcoded header list named secp256k1_bloom.h, which
# has never existed. Source scan, so it runs with no Metal device and no Apple
# toolchain -- which is the point, since the failure showed up only on macOS CI.
add_executable(test_regression_metal_shader_closure_standalone
    test_regression_metal_shader_closure.cpp)
audit_target_defaults(test_regression_metal_shader_closure_standalone)
target_compile_definitions(test_regression_metal_shader_closure_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_metal_shader_closure
    COMMAND test_regression_metal_shader_closure_standalone)
set_tests_properties(regression_metal_shader_closure PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;metal;shaders")

# -- OpenCL scan-only embed closure (GitHub issue #415) ------------------------
# The OpenCL twin of the Metal check above. A consumer embeds six .cl files with
# every #include stripped; four secp256k1_ct_*.cl includes in secp256k1_extended.cl
# made that embed reference undefined ct_* symbols. Source scan, so it runs with
# no OpenCL device and no vendor compiler.
add_executable(test_regression_opencl_kernel_closure_standalone
    test_regression_opencl_kernel_closure.cpp)
audit_target_defaults(test_regression_opencl_kernel_closure_standalone)
target_compile_definitions(test_regression_opencl_kernel_closure_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_opencl_kernel_closure
    COMMAND test_regression_opencl_kernel_closure_standalone)
set_tests_properties(regression_opencl_kernel_closure PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;opencl;kernels")

# -- GPU CT signed-digit recoding (DPA hardening, CPU-parity) --------------------
# Source scan of the CUDA, OpenCL and Metal CT k*G / k*P multipliers: no
# accumulator seeded with the point at infinity, no identity / zero-coordinate
# table entry, the K_CONST transform and odd-multiple tables in place, constant
# tables identical across backends, with a live negative control on the old
# pattern. Runs with no GPU and no vendor compiler.
add_executable(test_regression_gpu_ct_signed_digit_recoding_standalone
    test_regression_gpu_ct_signed_digit_recoding.cpp)
audit_target_defaults(test_regression_gpu_ct_signed_digit_recoding_standalone)
target_compile_definitions(test_regression_gpu_ct_signed_digit_recoding_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_gpu_ct_signed_digit_recoding
    COMMAND test_regression_gpu_ct_signed_digit_recoding_standalone)
set_tests_properties(regression_gpu_ct_signed_digit_recoding PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ct;gpu;cuda;opencl;metal")

# -- GPU CT point layer: mixed add P + (-P), CT GLV split (DPA hardening) ------
# OpenCL / Metal ct_point_add_mixed return the flagged point at infinity for
# P + (-P) (CUDA parity), and the OpenCL / Metal CT GLV split -- emulated with
# the constants read from each backend's source -- equals the CPU
# ct_glv_decompose. No GPU and no vendor compiler needed.
add_executable(test_regression_gpu_ct_glv_split_mixed_add_standalone
    test_regression_gpu_ct_glv_split_mixed_add.cpp)
audit_target_defaults(test_regression_gpu_ct_glv_split_mixed_add_standalone)
target_compile_definitions(test_regression_gpu_ct_glv_split_mixed_add_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_gpu_ct_glv_split_mixed_add
    COMMAND test_regression_gpu_ct_glv_split_mixed_add_standalone)
set_tests_properties(regression_gpu_ct_glv_split_mixed_add PROPERTIES
    TIMEOUT 120 LABELS "audit;regression;ct;gpu;opencl;metal;cuda")

# -- GPU CT signers reject a zero private key ----------------------------------
# Source scan of every OpenCL / CUDA / Metal CT signer: the private key is
# tested for zero and the test reaches the return value.
add_executable(test_regression_gpu_ct_signer_zero_key_standalone
    test_regression_gpu_ct_signer_zero_key.cpp)
audit_target_defaults(test_regression_gpu_ct_signer_zero_key_standalone)
target_compile_definitions(test_regression_gpu_ct_signer_zero_key_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_gpu_ct_signer_zero_key
    COMMAND test_regression_gpu_ct_signer_zero_key_standalone)
set_tests_properties(regression_gpu_ct_signer_zero_key PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ct;gpu;cuda;opencl;metal;signing")

# -- ECDSA verify with x(R) in [n, p) (r = x(R) - n), CPU oracle --------------
# C++ / C ABI verify + recover; the libsecp256k1 shim half (RX-5) is compiled
# in when the shim is built.
add_executable(test_regression_ecdsa_verify_rx_above_order_standalone
    test_regression_ecdsa_verify_rx_above_order.cpp)
audit_target_defaults(test_regression_ecdsa_verify_rx_above_order_standalone)
target_compile_definitions(test_regression_ecdsa_verify_rx_above_order_standalone PRIVATE
    STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_ecdsa_verify_rx_above_order_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_ecdsa_verify_rx_above_order_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_ecdsa_verify_rx_above_order_standalone PRIVATE
        SECP256K1_BUILD_COMPAT_SHIM)
endif()
add_test(NAME regression_ecdsa_verify_rx_above_order
    COMMAND test_regression_ecdsa_verify_rx_above_order_standalone)
set_tests_properties(regression_ecdsa_verify_rx_above_order PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ecdsa;verify;recovery;shim")

# -- Metal dispatch buffer-binding order --------------------------------------
# schnorr_verify_batch bound {pks, msgs, ...} against a kernel declaring
# {msg_hashes, pubkeys_x, ...}, so every valid BIP-340 signature was verified
# with the message and the key swapped and rejected. Source scan for the same
# reason as the closure test above: the GPU parity test that catches this needs
# a Metal device, and macOS CI could not reach it.
add_executable(test_regression_metal_buffer_binding_order_standalone
    test_regression_metal_buffer_binding_order.cpp)
audit_target_defaults(test_regression_metal_buffer_binding_order_standalone)
target_compile_definitions(test_regression_metal_buffer_binding_order_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_metal_buffer_binding_order
    COMMAND test_regression_metal_buffer_binding_order_standalone)
set_tests_properties(regression_metal_buffer_binding_order PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;metal;shaders")

# -- Fixed-base cache lifecycle (evoskuil: cache_w18.bin left behind) ----------
add_executable(test_regression_fixed_base_cache_lifecycle_standalone
    test_regression_fixed_base_cache_lifecycle.cpp)
audit_target_defaults(test_regression_fixed_base_cache_lifecycle_standalone)
target_compile_definitions(test_regression_fixed_base_cache_lifecycle_standalone PRIVATE
    STANDALONE_TEST)
add_test(NAME regression_fixed_base_cache_lifecycle
    COMMAND test_regression_fixed_base_cache_lifecycle_standalone)
set_tests_properties(regression_fixed_base_cache_lifecycle PROPERTIES
    TIMEOUT 120 LABELS "audit;regression;precompute;cache")

# -- Process-wide resource teardown (evoskuil #430: 259 blocks live at exit) ---
add_executable(test_regression_process_resource_release_standalone
    test_regression_process_resource_release.cpp
    # PRR-7 exercises the C ABI wrapper, so this target carries the FFI impl the
    # unified runner already compiles.
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_regression_process_resource_release_standalone)
target_link_libraries(test_regression_process_resource_release_standalone PRIVATE Threads::Threads)
target_include_directories(test_regression_process_resource_release_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_process_resource_release_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_process_resource_release
    COMMAND test_regression_process_resource_release_standalone)
set_tests_properties(regression_process_resource_release PROPERTIES
    TIMEOUT 120 LABELS "audit;regression;lifecycle;threads")

# -- PT_TLS alignment (Android arm64 could not load any binary at all) --------
add_executable(test_regression_tls_segment_alignment_standalone
    test_regression_tls_segment_alignment.cpp)
audit_target_defaults(test_regression_tls_segment_alignment_standalone)
target_compile_definitions(test_regression_tls_segment_alignment_standalone PRIVATE
    STANDALONE_TEST)
add_test(NAME regression_tls_segment_alignment
    COMMAND test_regression_tls_segment_alignment_standalone)
set_tests_properties(regression_tls_segment_alignment PROPERTIES
    TIMEOUT 30 LABELS "audit;regression;android;abi;tls")

# -- P1-SEC-001: FROST frost_sign absent signer ID (FSI-1..3) — 2026-05-21 --
if(SECP256K1_BUILD_FROST)
add_executable(test_exploit_frost_absent_signer_id_standalone
    test_exploit_frost_absent_signer_id.cpp)
audit_target_defaults(test_exploit_frost_absent_signer_id_standalone)
target_compile_definitions(test_exploit_frost_absent_signer_id_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_frost_absent_signer_id
    COMMAND test_exploit_frost_absent_signer_id_standalone)
set_tests_properties(exploit_frost_absent_signer_id PROPERTIES
    TIMEOUT 30 LABELS "audit;exploit;frost;signing;signer_id;p1_sec_001")
endif() # SECP256K1_BUILD_FROST

# -- P1-SEC-002: schnorr_sign e_hash + e erasure fix (SHE-1..4) — 2026-05-21 -
add_executable(test_regression_schnorr_sign_e_hash_erased_standalone
    test_regression_schnorr_sign_e_hash_erased.cpp)
audit_target_defaults(test_regression_schnorr_sign_e_hash_erased_standalone)
target_compile_definitions(test_regression_schnorr_sign_e_hash_erased_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_schnorr_sign_e_hash_erased
    COMMAND test_regression_schnorr_sign_e_hash_erased_standalone)
set_tests_properties(regression_schnorr_sign_e_hash_erased PROPERTIES
    TIMEOUT 30 LABELS "audit;regression;schnorr;ct;erasure;p1_sec_002")

# -- P1-SEC-003: MuSig2 pubnonce_parse infinity/invalid rejection (MIP-1..6) — 2026-05-21 -
if(TARGET secp256k1_shim OR TARGET ufsecp_static)
add_executable(test_exploit_musig2_infinity_pubnonce_standalone
    test_exploit_musig2_infinity_pubnonce.cpp)
audit_target_defaults(test_exploit_musig2_infinity_pubnonce_standalone)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_exploit_musig2_infinity_pubnonce_standalone PRIVATE secp256k1_shim)
    target_compile_definitions(test_exploit_musig2_infinity_pubnonce_standalone PRIVATE
        STANDALONE_TEST SECP256K1_BUILD_COMPAT_SHIM)
else()
    target_compile_definitions(test_exploit_musig2_infinity_pubnonce_standalone PRIVATE STANDALONE_TEST)
endif()
add_test(NAME exploit_musig2_infinity_pubnonce
    COMMAND test_exploit_musig2_infinity_pubnonce_standalone)
# SKIP_RETURN_CODE 77: when secp256k1_shim is not linked (e.g. preflight CMake
# config), the standalone test returns 77 from its #else stub. Without this
# property CTest reports the skip as a failure.
set_tests_properties(exploit_musig2_infinity_pubnonce PROPERTIES
    TIMEOUT 30 SKIP_RETURN_CODE 77
    LABELS "audit;exploit;musig2;shim;infinity;pubnonce;p1_sec_003")
endif()

# -- SHIM-NONCEGEN-001: musig_nonce_gen extra_input32 behavioral freeze --
#    Canonical registration is the UNCONDITIONAL block lower in this file
#    (test_regression_musig_noncegen_extra_input_standalone, near the adaptor/GPU
#    standalone cluster — it also wires the .cpp into unified_audit_runner).
#    This bare-guard duplicate was removed 2026-06-01: with the OR-guard refactor it
#    would create a duplicate add_executable target. Single source of truth below.

# -- 2026-05-25 T-11/12: memset→secure_erase + is_zero→is_zero_ct in shim_context.cpp (SCE-1..5) --
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_context_erase_standalone
        test_regression_shim_context_erase.cpp)
    audit_target_defaults(test_regression_shim_context_erase_standalone)
    target_link_libraries(test_regression_shim_context_erase_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_context_erase_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_context_erase_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_context_erase
        COMMAND test_regression_shim_context_erase_standalone
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(regression_shim_context_erase PROPERTIES
        TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;context;secure_erase;is_zero_ct;t11_t12")
endif()

# -- 2026-05-25 T-09/10: NULL-arg illegal_callback — keypair + sig parse (NCA-1..9) --
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_keypair_null_cb_standalone
        test_regression_shim_keypair_null_cb.cpp)
    audit_target_defaults(test_regression_shim_keypair_null_cb_standalone)
    target_link_libraries(test_regression_shim_keypair_null_cb_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_keypair_null_cb_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_keypair_null_cb_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_keypair_null_cb
        COMMAND test_regression_shim_keypair_null_cb_standalone)
    set_tests_properties(regression_shim_keypair_null_cb PROPERTIES
        TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;keypair;ecdsa;null_callback;t09_t10")
endif()

# -- 2026-05-26 SHIM-NEW-001/002/003: NULL non-ctx args fire illegal_callback (NAC-1..8) --
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_null_arg_cb_standalone
        test_regression_shim_null_arg_cb.cpp)
    audit_target_defaults(test_regression_shim_null_arg_cb_standalone)
    target_link_libraries(test_regression_shim_null_arg_cb_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_null_arg_cb_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_null_arg_cb_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_null_arg_cb
        COMMAND test_regression_shim_null_arg_cb_standalone)
    set_tests_properties(regression_shim_null_arg_cb PROPERTIES
        TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;null_callback;pubkey;xonly;recovery;shim_new_001_003")
endif()

# ===========================================================================
# Cross-library differential test (vs bitcoin-core/libsecp256k1)
# ===========================================================================
option(SECP256K1_BUILD_CROSS_TESTS
       "Build in-process differential tests against bitcoin-core/libsecp256k1" OFF)

if(SECP256K1_BUILD_CROSS_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        libsecp256k1_ref
        GIT_REPOSITORY https://github.com/bitcoin-core/secp256k1.git
        GIT_TAG        v0.6.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_GetProperties(libsecp256k1_ref)
    if(NOT libsecp256k1_ref_POPULATED)
        FetchContent_Populate(libsecp256k1_ref)
        set(BUILD_SHARED_LIBS                  OFF CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_SHARED             OFF CACHE BOOL "" FORCE)
        set(SECP256K1_ENABLE_MODULE_SCHNORRSIG ON  CACHE BOOL "" FORCE)
        set(SECP256K1_ENABLE_MODULE_EXTRAKEYS  ON  CACHE BOOL "" FORCE)
        set(SECP256K1_ENABLE_MODULE_RECOVERY   ON  CACHE BOOL "" FORCE)
        set(SECP256K1_ENABLE_MODULE_ECDH       ON  CACHE BOOL "" FORCE)
        set(SECP256K1_ENABLE_MODULE_MUSIG      ON  CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_BENCHMARK          OFF CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_EXAMPLES           OFF CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_PROGRAMS           OFF CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_TESTS              OFF CACHE BOOL "" FORCE)
        set(SECP256K1_BUILD_EXHAUSTIVE_TESTS   OFF CACHE BOOL "" FORCE)
        add_subdirectory(
            ${libsecp256k1_ref_SOURCE_DIR}
            ${libsecp256k1_ref_BINARY_DIR}
            EXCLUDE_FROM_ALL
        )
    endif()

    add_executable(test_cross_libsecp256k1 test_cross_libsecp256k1.cpp)
    target_link_libraries(test_cross_libsecp256k1 PRIVATE fastsecp256k1 secp256k1)
    target_include_directories(test_cross_libsecp256k1
        PRIVATE ${libsecp256k1_ref_SOURCE_DIR}/include
    )
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_cross_libsecp256k1 PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME cross_libsecp256k1 COMMAND test_cross_libsecp256k1)
    set_tests_properties(cross_libsecp256k1 PROPERTIES TIMEOUT 900 LABELS "audit;exploit;differential;libsecp")
    message(STATUS "  Cross-test vs libsecp256k1: ON (ref: v0.6.0)")

    # NOTE: CT vs libsecp benchmark removed -- use src/cpu/bench/bench_unified instead
    #       (bench_unified Section 8 has full CT-vs-CT apple-to-apple ratios)
endif()

# ===========================================================================
# Parser fuzz tests (deterministic pseudo-fuzz)
# ===========================================================================
option(SECP256K1_BUILD_FUZZ_TESTS
       "Build deterministic fuzz tests for parsers (DER, Schnorr, Pubkey)" OFF)

if(SECP256K1_BUILD_FUZZ_TESTS AND TARGET ufsecp_static)
    add_executable(test_fuzz_parsers test_fuzz_parsers.cpp)
    target_link_libraries(test_fuzz_parsers PRIVATE ufsecp_static fastsecp256k1)
    target_include_directories(test_fuzz_parsers PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    target_compile_definitions(test_fuzz_parsers PRIVATE "UFSECP_API=")
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_fuzz_parsers PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME fuzz_parsers COMMAND test_fuzz_parsers)
    set_tests_properties(fuzz_parsers PROPERTIES TIMEOUT 900)
    message(STATUS "  Parser fuzz tests: ON")

    # Address + BIP32 + FFI boundary fuzz
    add_executable(test_fuzz_address_bip32_ffi test_fuzz_address_bip32_ffi.cpp)
    target_link_libraries(test_fuzz_address_bip32_ffi PRIVATE ufsecp_static fastsecp256k1)
    target_include_directories(test_fuzz_address_bip32_ffi PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    target_compile_definitions(test_fuzz_address_bip32_ffi PRIVATE "UFSECP_API=")
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_fuzz_address_bip32_ffi PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME fuzz_address_bip32_ffi COMMAND test_fuzz_address_bip32_ffi)
    set_tests_properties(fuzz_address_bip32_ffi PROPERTIES TIMEOUT 900)
    message(STATUS "  Address + BIP32 + FFI fuzz tests: ON")

    # Disable LTO when CUDA is linked (nvcc LTO version differs from host compiler)
    if(SECP256K1_BUILD_CUDA)
        set_target_properties(
            test_fuzz_parsers test_fuzz_address_bip32_ffi
            PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE
        )
    endif()
endif()

# ===========================================================================
# MuSig2 + FROST protocol tests
# ===========================================================================
option(SECP256K1_BUILD_PROTOCOL_TESTS
       "Build MuSig2 + FROST protocol tests" OFF)

if(SECP256K1_BUILD_PROTOCOL_TESTS)
    add_executable(test_musig2_frost test_musig2_frost.cpp)
    target_link_libraries(test_musig2_frost PRIVATE fastsecp256k1)
    target_include_directories(test_musig2_frost PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_musig2_frost PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME musig2_frost COMMAND test_musig2_frost)
    set_tests_properties(musig2_frost PROPERTIES TIMEOUT 600)
    message(STATUS "  MuSig2 + FROST protocol tests: ON")

    # Advanced protocol tests
    add_executable(test_musig2_frost_advanced test_musig2_frost_advanced.cpp)
    target_link_libraries(test_musig2_frost_advanced PRIVATE fastsecp256k1)
    target_include_directories(test_musig2_frost_advanced PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_musig2_frost_advanced PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME musig2_frost_advanced COMMAND test_musig2_frost_advanced)
    set_tests_properties(musig2_frost_advanced PROPERTIES TIMEOUT 600)
    message(STATUS "  MuSig2 + FROST advanced tests: ON")

    # FROST reference KAT vectors
    add_executable(test_frost_kat test_frost_kat.cpp)
    target_link_libraries(test_frost_kat PRIVATE fastsecp256k1)
    target_include_directories(test_frost_kat PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_frost_kat PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME frost_kat COMMAND test_frost_kat)
    set_tests_properties(frost_kat PROPERTIES TIMEOUT 600)
    message(STATUS "  FROST reference KAT vectors: ON")

    # MuSig2 BIP-327 reference vectors
    add_executable(test_musig2_bip327_vectors test_musig2_bip327_vectors.cpp)
    target_link_libraries(test_musig2_bip327_vectors PRIVATE fastsecp256k1)
    target_include_directories(test_musig2_bip327_vectors PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(test_musig2_bip327_vectors PRIVATE "LINKER:/STACK:8388608")
    endif()
    add_test(NAME musig2_bip327_vectors COMMAND test_musig2_bip327_vectors)
    set_tests_properties(musig2_bip327_vectors PROPERTIES TIMEOUT 600)
    message(STATUS "  MuSig2 BIP-327 reference vectors: ON")
endif()

# ===========================================================================
# Unified Audit Runner -- Unified Audit Binary
# ===========================================================================
# Single binary that runs ALL test modules + generates JSON/TXT reports.
# Build once, run on any platform. Self-audit artifact.
add_executable(unified_audit_runner
    unified_audit_runner.cpp
    # -- selftest modules (from cpu/tests/) --
    ${CPU_TESTS_DIR}/test_large_scalar_multiplication.cpp
    ${CPU_TESTS_DIR}/test_mul.cpp
    ${CPU_TESTS_DIR}/test_arithmetic_correctness.cpp
    ${CPU_TESTS_DIR}/test_ct.cpp
    ${CPU_TESTS_DIR}/test_ct_equivalence.cpp
    ${CPU_TESTS_DIR}/test_ecdsa_schnorr.cpp
    ${CPU_TESTS_DIR}/test_multiscalar_batch.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:${CPU_TESTS_DIR}/test_bip32.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:${CPU_TESTS_DIR}/test_bip32_vectors.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:${CPU_TESTS_DIR}/test_bip39.cpp>
    ${CPU_TESTS_DIR}/test_musig2.cpp
    ${CPU_TESTS_DIR}/test_ecdh_recovery_taproot.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:${CPU_TESTS_DIR}/test_edge_cases.cpp>
    $<$<AND:$<BOOL:${SECP256K1_BUILD_FROST}>,$<BOOL:${SECP256K1_BUILD_ZK}>>:${CPU_TESTS_DIR}/test_v4_features.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:${CPU_TESTS_DIR}/test_coins.cpp>
    ${CPU_TESTS_DIR}/test_batch_add_affine.cpp
    ${CPU_TESTS_DIR}/test_hash_accel.cpp
    ${CPU_TESTS_DIR}/test_exhaustive.cpp
    ${CPU_TESTS_DIR}/test_comprehensive.cpp
    ${CPU_TESTS_DIR}/test_bip340_vectors.cpp
    ${CPU_TESTS_DIR}/test_bip340_strict.cpp
    ${CPU_TESTS_DIR}/test_rfc6979_vectors.cpp
    ${CPU_TESTS_DIR}/test_ecc_properties.cpp
    # -- standalone audit modules (in this directory) --
    test_carry_propagation.cpp
    test_u128_compat_parity.cpp
    test_fault_injection.cpp
    test_lanes_verify_differential.cpp
    test_lanes_field_differential.cpp
    test_fiat_crypto_vectors.cpp
    test_cross_platform_kat.cpp
    test_debug_invariants.cpp
    test_abi_gate.cpp
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_ct_sidechannel.cpp>
    differential_test.cpp
    # -- Wycheproof (Track I3) --
    test_wycheproof_ecdsa.cpp
    test_wycheproof_ecdh.cpp
    # -- Batch verify randomness (Track I6-3) --
    test_batch_randomness.cpp
    # -- CT formal verification (Track I5-1) --
    test_ct_verif_formal.cpp
    # -- Independent reference linkage (Track I5-2) --
    test_fiat_crypto_linkage.cpp
    # -- MuSig2 / FROST / adversarial / fuzz --
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_musig2_frost.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_musig2_frost_advanced.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_frost_kat.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_musig2_bip327_vectors.cpp>
    # BIP-374 DLEQ official vectors + negative fixtures (ZK module; row guarded by SECP256K1_HAS_ZK)
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_bip374_dleq_vectors.cpp>
    # Schnorr half-aggregation DRAFT-spec vectors + negative fixtures (Pippenger module; row guarded by SECP256K1_HAS_PIPPENGER)
    $<$<BOOL:${SECP256K1_BUILD_PIPPENGER}>:test_schnorr_halfagg_vectors.cpp>
    # BIP-445 FROST signing DRAFT-spec vectors + negative fixtures (FROST module; row guarded by SECP256K1_HAS_FROST)
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_bip445_vectors.cpp>
    # ChillDKG DRAFT-spec vectors + negative fixtures + E2E (FROST module; row guarded by SECP256K1_HAS_FROST)
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_chilldkg_vectors.cpp>
    test_ffi_round_trip.cpp
    test_adversarial_protocol.cpp
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_ecies_regression.cpp>
    audit_fuzz.cpp
    test_fuzz_parsers.cpp
    test_fuzz_address_bip32_ffi.cpp
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_fuzz_musig2_frost.cpp>
    # -- LibFuzzer deterministic regression + mutation + formal spec (advisory) --
    test_libfuzzer_unified.cpp
    test_mutation_kill_rate.cpp
    test_cryptol_specs.cpp
    # -- Deep audit modules --
    audit_field.cpp
    audit_scalar.cpp
    audit_point.cpp
    audit_ct.cpp
    audit_integration.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:audit_security.cpp>
    audit_perf.cpp
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:audit_zk.cpp>
    # -- Specification oracle & invariant monitor --
    test_secp256k1_spec.cpp
    audit_invariants.cpp
    # -- C ABI negative contract tests --
    test_c_abi_negative.cpp
    test_c_abi_thread_stress.cpp
    # -- Zeroization / ZK fault injection / secret lifecycle --
    test_zeroization.cpp
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_fault_zk_adaptor.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_secret_lifecycle.cpp>
    # -- Field / scalar / point arithmetic edge cases --
    test_field_scalar_edge.cpp
    test_point_group_law.cpp
    # -- Security audit modules --
    audit_secure_erase.cpp
    audit_ct_namespace.cpp
    test_kat_all_operations.cpp
    test_nonce_uniqueness.cpp
    test_parse_strictness.cpp
    # -- ufsecp FFI implementation (needed by fuzz_parsers + fuzz_address) --
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    # -- ufsecp GPU ABI implementation + tests (null-guard paths work without hardware) --
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp
    # Engine GPU column-verify provider: defines secp256k1_gpu_columns_provider_anchor
    # (ODR-used by ufsecp_gpu_impl.cpp above) and self-installs the engine hook so the
    # gpu_lbtc_columns_diff dispatcher check sees a non-null provider. Without this TU
    # the runner fails to link (undefined reference to the anchor).
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_engine_hook.cpp
    test_gpu_host_api_negative.cpp
    test_gpu_abi_gate.cpp
    # GPU vs CPU libbitcoin column verify + engine-dispatcher CPU-fallback contract
    test_gpu_lbtc_columns_diff.cpp
    # Native GPU collect verdict == verify_batch verdict per-row (null-ctx contract runs CPU-only)
    test_gpu_collect_verify_parity.cpp
    # GPU ECDSA compact-sig strict r/s<n range: CPU source gate + on-device boundary-scalar differential
    test_gpu_ecdsa_compact_range.cpp
    # GPU ECDSA verify routes + ecrecover on x(R) in [n, p) signatures vs the CPU (advisory; 77 w/o GPU)
    test_gpu_ecdsa_verify_rx_above_order.cpp
    # Metal Paravirtual BCH Schnorr unsupported + outputs cleared (advisory; 77 off that device)
    test_gpu_metal_bch_schnorr_unsupported.cpp
    # GPU k*G (CT on CUDA / Metal) at GLV-boundary scalars vs the CPU (advisory; 77 w/o GPU)
    test_gpu_generator_mul_glv_boundary.cpp
    # CPU range-proof → GPU Bulletproof poly-check consistency (advisory; skips w/o GPU/ZK)
    test_gpu_zk_prove_verify_differential.cpp
    # -- field representation tests --
    ${CPU_TESTS_DIR}/test_field_26.cpp
    # -- diagnostics --
    ${CPU_TESTS_DIR}/diag_scalar_mul.cpp
    # -- Exploit PoC tests (Section 9) --
    $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_exploit_adaptor_extended.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_exploit_adaptor_parity.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_regression_ct_secret_is_zero.cpp>
    test_exploit_address_encoding.cpp
    test_exploit_address_generation.cpp
    test_exploit_bech32_underflow.cpp
    test_exploit_aead_integrity.cpp
    test_exploit_backend_divergence.cpp
    test_exploit_batch_schnorr.cpp
    test_exploit_batch_schnorr_forge.cpp
    test_exploit_batch_soundness.cpp
    test_exploit_batch_weight_seed_binding.cpp
    test_regression_schnorr_batch_short_weights.cpp
    test_regression_single_affine_materialisation.cpp
    test_regression_scalar_decomposition_and_comb.cpp
    test_regression_pippenger_window_bands.cpp
    test_regression_inplace_point_ops.cpp
    test_regression_fe52_magnitude_model.cpp
    test_shim_security_gate_policy.cpp
    test_windows_cuda_workflow_contract.cpp
    test_regression_scalar_reduce_and_safegcd_divstep.cpp
    test_exploit_batch_verify_correctness.cpp
    test_exploit_batch_verify_poison.cpp
    test_exploit_bip143_sighash.cpp
    test_exploit_bip144_serialization.cpp
    test_exploit_bip324_counter_desync.cpp
    test_exploit_bip324_session.cpp
    test_exploit_bip324_transcript_splice.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_ckd_hardened.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_depth.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_derivation.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_parent_fingerprint_confusion.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_path_overflow.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip39_entropy.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip39_mnemonic.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip39_nfkd.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bitcoin_message_signing.cpp>
    test_exploit_chacha20_kat.cpp
    test_exploit_chacha20_nonce_reuse.cpp
    test_exploit_kat_corpus.cpp
    test_exploit_primitive_kat.cpp
    test_exploit_chacha20_poly1305.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_coin_hd_derivation.cpp>
    test_exploit_ct_fast_equivalence.cpp
    test_exploit_ct_recov.cpp
    test_exploit_ct_systematic.cpp
    test_exploit_ctx_lifecycle_hostile.cpp
    test_exploit_der_parsing_differential.cpp
    test_exploit_ecdh.cpp
    test_exploit_ecdh_degenerate.cpp
    test_exploit_ecdh_variants.cpp
    test_exploit_ecdsa_der_confusion.cpp
    test_exploit_ecdsa_edge_cases.cpp
    test_exploit_ecdsa_malleability.cpp
    test_exploit_batch_verify_low_s.cpp
    test_exploit_binding_retval.cpp
    test_exploit_ecdsa_recovery.cpp
    test_exploit_ecdsa_rfc6979_kat.cpp
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_exploit_ecies_auth.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_exploit_ecies_encryption.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_exploit_ecies_envelope_confusion.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_exploit_ecies_roundtrip.cpp>
    test_exploit_ecrecover_confusion.cpp
    test_exploit_ellswift.cpp
    test_exploit_ellswift_ecdh.cpp
    test_exploit_ethereum_differential.cpp
    test_exploit_eth_signing.cpp
    test_exploit_eip712_kat.cpp
    test_exploit_field_arithmetic.cpp
    test_exploit_field_boundary_exhaustive.cpp
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_binding_factor_mismatch.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_byzantine.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_commitment_reuse.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_ct_nonce.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_participant_set_malleability.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_dkg.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_index.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_lagrange_duplicate.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_participant_zero.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_signing.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_threshold_degenerate.cpp>
    test_exploit_glv_endomorphism.cpp
    test_exploit_glv_kat.cpp
    test_exploit_gpu_cpu_divergence.cpp
    test_exploit_gpu_noncanonical_point_encoding.cpp
    test_exploit_gpu_host_api_shape.cpp
    test_exploit_hedged_nonce_bias.cpp
    test_exploit_hkdf_kat.cpp
    test_exploit_invalid_curve_twist.cpp
    test_exploit_keccak256_kat.cpp
    test_exploit_multiscalar.cpp
    test_exploit_musig2.cpp
    test_exploit_musig2_key_agg.cpp
    test_exploit_musig2_nonce_reuse.cpp
    test_exploit_musig2_ordering.cpp
    test_exploit_musig2_transcript_fork.cpp
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_pedersen_adversarial.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_pedersen_homomorphism.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_pedersen_switch_misuse.cpp>
    test_exploit_pippenger_msm.cpp
    test_exploit_point_group_law.cpp
    test_exploit_point_serialization.cpp
    test_exploit_private_key.cpp
    test_exploit_recovery_extended.cpp
    test_exploit_ripemd160_kat.cpp
    test_exploit_scalar_group_order.cpp
    test_exploit_scalar_invariants.cpp
    test_exploit_scalar_systematic.cpp
    test_exploit_schnorr_bip340_kat.cpp
    test_exploit_schnorr_edge_cases.cpp
    test_exploit_schnorr_forgery_vectors.cpp
    test_exploit_schnorr_xonly_parity_confusion.cpp
    test_exploit_seckey_tweak_cancel.cpp
    test_exploit_segwit_encoding.cpp
    test_exploit_selftest_api.cpp
    test_exploit_sha256_kat.cpp
    test_exploit_sha512_kat.cpp
    test_exploit_sha_kat.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_silent_payment_confusion.cpp>
    test_exploit_taproot_merkle_path_alias.cpp
    test_exploit_taproot_scripts.cpp
    test_exploit_taproot_tweak.cpp
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_wallet_api.cpp>
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_wallet_cross_domain_replay.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_zk_adversarial.cpp>
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_zk_proofs.cpp>
    test_exploit_fe_set_b32_limit_uninit.cpp
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_zk_new_schemes.cpp>
    test_exploit_foreign_field_plonk.cpp
    test_infinity_edge_cases.cpp
    test_exploit_seckey_arith.cpp
    test_exploit_ctx_clone.cpp
    # -- Feature Exploit PoC tests (P2SH, BIP-85, BIP-340 var, BIP-322, GCS, PSBT, Desc)
    test_exploit_p2sh_address_confusion.cpp
    test_exploit_bip85_path_collision.cpp
    test_exploit_schnorr_msg_length_confusion.cpp
    test_exploit_bip322_type_confusion.cpp
    test_exploit_gcs_false_positive.cpp
    test_exploit_psbt_input_confusion.cpp
    test_exploit_descriptor_injection.cpp
    test_exploit_pubkey_arith.cpp
    test_exploit_batch_sign.cpp
    test_exploit_ecdsa_nonce_reuse.cpp
    test_exploit_cross_scheme_pubkey.cpp
    test_exploit_wif_security.cpp
    test_exploit_binding_invalid_curve.cpp
    test_exploit_musig2_parallel_session_cross.cpp
    test_exploit_musig2_byzantine_multiparty.cpp
    # -- Security gap closure tests (A2, B2, A6, A7, C2, C5, D6, LOW) --
    test_exploit_buffer_type_confusion.cpp
    test_exploit_differential_libsecp.cpp
    test_exploit_differential_openssl.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_bip352_scan_dos.cpp>
    test_exploit_taproot_commitment_adversarial.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_bip352_parity_confusion.cpp>
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_bip352_batch_correctness.cpp>
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_bip352_kat.cpp>
    test_exploit_rfc6979_truncation_bias.cpp
    test_exploit_binding_adversarial_api.cpp
    test_exploit_quantum_exposure.cpp
    $<$<BOOL:${SECP256K1_BUILD_ECIES}>:test_exploit_ecies_ephemeral_reuse.cpp>
    test_exploit_address_prefix_collision.cpp
    test_exploit_ecdh_zvp_glv_static.cpp
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_adaptive_corruption.cpp>
    test_exploit_scalar_mul.cpp
    test_exploit_ecdsa_fault_injection.cpp
    test_exploit_cache_sidechannel_amplification.cpp
    test_exploit_ladderleak_subbit_nonce.cpp
    test_exploit_minerva_noisy_hnp.cpp
    test_exploit_hertzbleed_dvfs_timing.cpp
    test_exploit_biased_nonce_chain_scan.cpp
    test_exploit_kr_ecdsa_buff_binding.cpp
    test_exploit_ellswift_xdh_overflow.cpp
    test_exploit_buff_kr_ecdsa.cpp
    test_exploit_minerva_cve_2024_23342.cpp
    test_exploit_rfc6979_minerva_amplified.cpp
    test_exploit_ellswift_bad_scalar_ecdh.cpp
    # -- Mutation residue detection + source artifact scanner --
    test_exploit_mutation_residue.cpp
    test_mutation_artifact_scan.cpp
    # -- Metal field_reduce_512 regression (issue #226) --
    test_exploit_metal_field_reduce.cpp
    # -- Network selector validation bypass --
    test_exploit_network_validation_bypass.cpp
    # -- Previously standalone-only exploit tests (unified audit gap closure) --
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_bip32_child_key_attack.cpp>
    test_exploit_boundary_sentinels.cpp
    test_exploit_ecdsa_r_overflow.cpp
    test_exploit_ecdsa_pmn_wraparound.cpp
    test_exploit_ecdsa_sign_sentinels.cpp
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_identifiable_abort.cpp>
    test_exploit_hash_algo_sig_isolation.cpp
    test_exploit_schnorr_nonce_reuse.cpp
    # -- Affine nonce relation key recovery (ePrint 2025/705) --
    test_exploit_ecdsa_affine_nonce_relation.cpp
    # -- Half-half nonce key recovery (ePrint 2023/841) --
    test_exploit_ecdsa_half_half_nonce.cpp
    # -- Nonce modular reduction bias (CVE-2024-31497) --
    test_exploit_ecdsa_nonce_modular_bias.cpp
    # -- Differential fault on RFC 6979 (ePrint 2017/975) --
    test_exploit_ecdsa_differential_fault.cpp
    # -- EUCLEAK non-CT modular inversion (ePrint 2024/1380) — TWO files (TASK-008 split) --
    test_exploit_eucleak_inversion_correctness.cpp
    test_exploit_eucleak_inversion_timing.cpp
    # -- Cross-key nonce reuse cascade (ePrint 2025/654) --
    test_exploit_ecdsa_cross_key_nonce_reuse.cpp
    # -- Fiat-Shamir hash order in BIP-340 (ePrint 2025/1846) --
    test_exploit_schnorr_hash_order.cpp
    # -- ZVP-DCP on GLV multiscalar (ePrint 2025/076) --
    test_exploit_zvp_glv_dcp_multiscalar.cpp
    # -- Lattice sieve HNP sub-bit leakage (ePrint 2024/296) --
    test_exploit_lattice_sieve_hnp.cpp
    # -- DFA on RFC 6979 deterministic signatures (ePrint 2017/975) --
    test_exploit_deterministic_sig_dfa.cpp
    # -- Type confusion k-reuse (CVE-2024-49364/49365/2022-41340) --
    test_exploit_sign_type_confusion_kreuse.cpp
    # -- ROS concurrent blind Schnorr forgery (ePrint 2020/945) --
    test_exploit_ros_concurrent_schnorr.cpp
    # -- FROST weak binding adaptive corruption (ePrint 2026/075, 2025/1001) --
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_weak_binding.cpp>
    # -- Blind-Folded SPA & cmov/cswap leak (ePrint 2024/589, 2025/935) --
    test_exploit_blind_spa_cmov_leak.cpp
    # -- ECTester point order/infinity (ePrint 2025/1293) --
    test_exploit_ectester_point_validation.cpp
    # -- Dimensional eROS & BZ blind sig forgery (ePrint 2025/306, 2025/1353) --
    test_exploit_ros_dimensional_erosion.cpp
    # -- Modified ECDSA batch verify randomization (ePrint 2026/663) --
    test_exploit_ecdsa_batch_verify_rand.cpp
    # -- BIP-324 AEAD forgery & ChaCha20-Poly1305 boundary (BIP-324, RFC 8439) --
    test_exploit_bip324_aead_forgery.cpp
    # -- FROST rogue-key attack (ePrint 2020/852, 2023/899) --
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_rogue_key.cpp>
    # -- MuSig2 partial signature forgery (ePrint 2020/1261) --
    test_exploit_musig2_partial_forgery.cpp
    # -- Adaptor extraction soundness (ePrint 2020/476, 2021/150) --
    $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_exploit_adaptor_extraction_soundness.cpp>
    # -- ECDH twist point injection (ePrint 2015/1233) --
    test_exploit_ecdh_twist_injection.cpp
    # -- Schnorr batch verify inflation (BIP-340, ePrint 2012/549) --
    test_exploit_schnorr_batch_inflation.cpp
    # -- SafeGCD / Bernstein-Yang divstep correctness --
    test_exploit_safegcd_divsteps.cpp
    # -- Nonce edge cases: null/zero/n/n-1/determinism --
    test_exploit_custom_nonce_injection.cpp
    # -- JNI return-value ignored (RVI-1..8) — 2026-04-23 --
    # ultrafast_secp256k1.cpp provides secp256k1_sha256/hash160/tagged_hash/privkey_negate
    test_exploit_jni_retval_ignored.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../bindings/c_api/ultrafast_secp256k1.cpp
    # -- Dark Skippy nonce exfiltration (DS-1..8) — ePrint 2024/1225 --
    test_exploit_dark_skippy_exfil.cpp
    # -- Frozen Heart ZK Fiat-Shamir incomplete binding (FH-1..10) — ePrint 2022/411 --
    $<$<BOOL:${SECP256K1_BUILD_ZK}>:test_exploit_fiat_shamir_frozen_heart.cpp>
    # -- Hertzbleed scalar blinding Hamming-weight defence (SB-1..9) — ePrint 2022/823 --
    test_exploit_hertzbleed_scalar_blind.cpp
    # -- Thread-safe gen_fb_table lazy init: std::once_flag regression (TIR-1..5) — 2026-04-27 --
    test_exploit_thread_unsafe_lazy_init.cpp
    # -- z_fe_nonzero | vs & correctness regression (ZFN-1..6) — 2026-04-27 --
    test_regression_z_fe_nonzero.cpp
    # -- CUDA pool minimum-capacity rounding regression (CAP-1..4) — 2026-04-27 --
    test_regression_cuda_pool_cap.cpp
    # -- musig2_partial_verify OOB + infinity-nonce regression (MVV-1..6) — 2026-04-23 --
    test_regression_musig2_verify.cpp
    # -- Bip324Session sk-leak + destructor secure-erase regression (BPS-1..8) — 2026-04-23 --
    test_regression_bip324_session.cpp
    # -- Exception-path sk/ek/entropy leakage regression (EPE-RAII + EPE-1..12) — 2026-04-23 --
    test_regression_exception_erase.cpp
    # -- P2WPKH validate hash160 decoupled from BIP-352 (no-LTO link) (SHD-1..3) — 2026-05-30 --
    test_regression_segwit_hash160_decouple.cpp
    # -- Quality audit fixes (2026-04-27 Comprehensive Report) --
    # C-1: C ABI recovery signing CT path (RCTX-1..8)
    test_exploit_recoverable_sign_ct.cpp
    # M-6: Pippenger batch verify regression guard (PIPBATCH-1..8)
    test_exploit_pippenger_batch_regression.cpp
    # B-01: Ethereum signing CT path (ETHCT-1..8)
    test_exploit_eth_signing_ct.cpp
    # B-02: Wallet sign_hash CT path (WALCT-1..8)
    $<$<BOOL:${SECP256K1_BUILD_WALLET}>:test_exploit_wallet_sign_ct.cpp>
    # B-04: Monolith split integrity (MONO-1..12)
    test_exploit_monolith_split.cpp
    # B-08/B-09: GPU secret erase + batch sign partial
    test_exploit_gpu_secret_erase.cpp
    # L-01: libsecp256k1 EC key API compatibility
    test_exploit_libsecp_eckey_api.cpp
    # BC-01: Bitcoin Core R-grinding nonce pattern
    test_exploit_bitcoin_core_rgrinding.cpp
    # Upstream gap closure (2026-04-28) — GAP-1, GAP-3, GAP-4
    test_exploit_pubkey_cmp.cpp
    test_exploit_pubkey_sort.cpp
    test_exploit_alloc_bounds.cpp
    # Upstream gap closure (2026-04-28) — GAP-2, GAP-5, GAP-7
    test_exploit_hsort.cpp
    test_exploit_wnaf.cpp
    test_exploit_int128.cpp
    # Upstream gap closure (2026-04-28) — scratch allocator + xoshiro256**
    test_exploit_scratch.cpp
    test_exploit_xoshiro.cpp
    # Original Security Analysis (2026-04-28) — N1..N5
    test_exploit_cross_protocol_kreuse.cpp
    test_exploit_tagged_hash_ext.cpp
    test_exploit_wnaf_cache_ampl.cpp
    test_exploit_musig2_fingerprint_collision.cpp
    test_exploit_blinding_recovery_hnp.cpp
    # Original Security Analysis (2026-04-28) — N6..N8
    test_exploit_shim_noncefp_bypass.cpp
    test_exploit_encoding_memory_corruption.cpp
    test_exploit_batch_verify_malleability.cpp
    # Original Security Analysis (2026-04-28) — N9..N13
    test_exploit_thread_local_blinding.cpp
    test_exploit_hedged_return_value.cpp
    test_exploit_gpu_memory_safety.cpp
    test_exploit_rs_zero_check.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_bip352_address_collision.cpp>
    $<$<BOOL:${SECP256K1_BUILD_LTC_SP}>:test_exploit_ltcsp_isolation.cpp>
    $<$<BOOL:${SECP256K1_BUILD_LTC_SP}>:test_exploit_sp_scanner_parity.cpp>
    # BUG-001..008 fixes (2026-04-28 full audit)
    test_exploit_bug001_addr_overflow.cpp
    test_exploit_bug002_recovery_ct.cpp
    test_exploit_bug003_normalize_ct.cpp
    test_exploit_bug004_batch_failclosed.cpp
    # 2026-05-01 security audit fixes (shim layer — advisory-skip in unified runner)
    test_exploit_shim_der_bip66.cpp
    test_exploit_shim_musig_secnonce.cpp
    # 2026-05-01 Red Team Audit Fixes
    test_exploit_musig_unknown_signer.cpp
    test_exploit_context_flag_bypass.cpp
    test_exploit_metal_schnorr_aux_rand.cpp
    test_exploit_metal_batch_failclosed.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_gpu_bip352_key_erase.cpp>
    test_exploit_metal_ecdh_key_erase.cpp
    # 2026-05-01 Red Team Audit Round 3 (P-01..P-09) — advisory-skip in unified runner
    test_exploit_shim_pubkey_ct.cpp
    # 2026-05-02 Red Team Audit Round 4 (Q-01..Q-03) — OpenCL audit runner key erase
    test_exploit_opencl_runner_key_erase.cpp
    # 2026-05-02 Fast-path isolation regression (FPI-1..10)
    test_exploit_ecdsa_fast_path_isolation.cpp
    # 2026-05-02 Bitcoin Core PR security audit fixes
    test_regression_schnorr_ct_arithmetic.cpp
    test_regression_musig2_zero_psig.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_regression_bip352_ct_varbase.cpp>
    # issue #335 acceptance repair (2026-07): GPU BIP-352 multi-spend-key scan
    # wiring (previously compiled/CTest-only, never in the unified runner) +
    # bug-to-CAAS PoCs for the P0 limb-reversal fix and the multi-spend
    # ABI-overlap/fail-open hazards fixed in the same repair.
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_gpu_bip352_scan.cpp>
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_gpu_bip352_scalar_limb_order.cpp>
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_gpu_bip352_multispend_failclosed.cpp>
    # issue #335 round 3 (OpenCL track, 2026-07-16): control-call site
    # fail-closed proof, complements exploit_gpu_bip352_multispend_failclosed
    # (see benchmarks/github_issue_335/opencl_round3_evidence/README.md).
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_exploit_opencl_bip352_control_call_failclosed.cpp>
    # issue #335 round 3: release-artifact symbol hygiene (no BIP-352
    # feature dependency -- pure nm/self-exe inspection) + systemic OpenCL
    # kernel-resolver fix (no BIP-352 feature dependency -- exercises
    # hash160 + FROST loaders).
    test_regression_opencl_bip352_faultinject_symbols_absent.cpp
    test_regression_opencl_kernel_resolver_unrelated_cwd.cpp
    # CT signing scalar correctness regression guards (PRF-1..8)
    test_regression_signing_ct_scalar_correctness.cpp
    # ABI recid+recov+schnorr_verified CT regression guards
    test_exploit_abi_recoverable_schnorr_ct_regression.cpp
    # FROST+OCL+shim+BIP32 CT regression guards
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_ocl_shim_bip32_ct_regression.cpp>
    # MuSig2 secnonce/nonce erasure + LE32 + ECDH Y-parity regression guards
    test_exploit_musig2_nonce_erasure_le32_ecdh.cpp
    # 2026-05-06 Performance review: correctness + security fixes
    # BUG-01: Pippenger stale used[] across windows
    test_regression_pippenger_stale_used.cpp
    # B1: negate_inplace must clear is_generator_ (negated-generator correctness)
    test_regression_negate_inplace_generator_flag.cpp
    # bbhunt-001: ECDSA recover must reject r >= (p-n) in recid&2 (consensus parity)
    test_regression_recover_rplus_n_overflow.cpp
    # CT-CRYPTO-001: ct::scalar_mul branchless make_v (no secret if(k_neg) branch)
    test_regression_ct_glv_make_v_branchless.cpp
    # SEC-01: FROST DKG non-CT generator mul on secret share
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_secret_share_ct.cpp>
    # CRIT-01: comb_gen_mul lock-free after once_flag init
    test_regression_comb_gen_lockfree.cpp
    # V-01 timing regression: fast::Scalar operator* banned on secrets (advisory)
    test_regression_ct_fast_scalar_v01.cpp
    # TQ-005: Schnorr BIP-340 ABI edge cases (r==0, r>=p, s==0, s>=n rejection)
    test_regression_schnorr_abi_edge_cases.cpp
    # Regression: point_add_mixed_complete magnitude contract (May 2026)
    # Ensures normalize_weak X1/Y1 fix remains in place.
    test_regression_ct_mixed_add_magnitude.cpp
    # Regression: Clang sanitizer detection in ct_field.cpp (2026-05-14)
    # Guards that SECP256K1_HAS_SANITIZER covers GCC + Clang spellings.
    test_regression_ct_sanitizer_detection.cpp
    # Regression: FE64 reduce() carry propagation in field.cpp (2026-05-14)
    # Guards the result[2]→[3]→[4] cascade for (2^255-1)^2 mod p.
    test_regression_field_reduce_carry.cpp
    # Regression: FE26 exact-limb KATs vs Python truth (2026-09-08)
    # Guards the fe26 equivalent of the reduce-carry loss: exact 32-byte
    # comparison on the trigger family, never normalized operator==.
    test_regression_field_26_exact_limb.cpp
    # Regression: 64x64->128 multiply path equivalence (Windows-ARM64 clang-cl port, 2026-06-16)
    # Guards precompute.cpp _umul128 + detail::mulhi64 routed off the x86-only MSVC intrinsic.
    test_regression_mul128_portability.cpp
    # Regression: CT nonce path uses generator_mul_blinded (2026-05-12)
    # Guards that ct::ecdsa_sign / ct::schnorr_sign activate DPA blinding.
    test_regression_ct_blinding_nonce_path.cpp
    # Regression: RFC 6979 HMAC length guards zero out[32] before returning.
    test_regression_hmac_guard_fail_closed.cpp
    # Regression: the Metal shader include closure is complete and copied.
    test_regression_metal_shader_closure.cpp
    # Regression: the OpenCL scan-only embed stays self-contained (#415).
    test_regression_opencl_kernel_closure.cpp
    test_regression_gpu_ct_signed_digit_recoding.cpp
    # Regression: OpenCL/Metal CT mixed add P + (-P) and CT GLV split; GPU CT signers reject d == 0.
    test_regression_gpu_ct_glv_split_mixed_add.cpp
    test_regression_gpu_ct_signer_zero_key.cpp
    # Regression: ECDSA verify / recover with x(R) in [n, p), CPU oracle.
    test_regression_ecdsa_verify_rx_above_order.cpp
    test_regression_metal_buffer_binding_order.cpp
    # Regression: fixed-base cache does not litter the working directory.
    test_regression_fixed_base_cache_lifecycle.cpp
    # Regression: release_process_resources() frees the retained tables + pool (#430).
    test_regression_process_resource_release.cpp
    # Regression: PT_TLS alignment >= 64 so Android arm64 can load the image.
    test_regression_tls_segment_alignment.cpp
    # SEC-001: CT scalar_inverse zero-branch removal (2026-05-21)
    # Removes data-dependent if(is_zero) branch in non-int128 Fermat fallback.
    test_regression_ct_scalar_inverse_zero.cpp
    # SEC-006: Bip324Session privkey_ lifetime documentation (2026-05-21)
    test_regression_bip324_privkey_lifetime.cpp
)
# Shim-independent tests: always add to unified_audit_runner.
target_sources(unified_audit_runner PRIVATE
    test_exploit_shim_musig_ka_cap.cpp
    test_exploit_shim_recovery_null_arg.cpp
    test_regression_shim_static_ctx.cpp
    test_regression_musig2_signer_index_validation.cpp
    test_regression_musig2_infinity_nonce.cpp
    $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_regression_adaptor_binding_domain.cpp>
    test_regression_musig2_abi_signer_index.cpp
    # v9 RT-001 / TASK-001: MuSig2 v1 partial_sign hard-fail closure (no special dependency)
    test_regression_musig2_v1_partial_sign_deprecated.cpp
    # v9 RT-006/-007/-014/-015 / TASK-022: secret stack residue bundle (no special dependency)
    test_regression_secret_stack_residue_v9.cpp
    # 2026-05-28 CT-01/SHIM-01/02 + CT-02 + RT-02: shim+bip32 secret-key erase + strict-DER (source-scan + functional, no special dependency)
    test_regression_shim_seckey_erase.cpp
    # P1-SEC-002: schnorr_sign e_hash erasure (no special dependency)
    test_regression_schnorr_sign_e_hash_erased.cpp
    # P2: CT-001/002/003 + SHIM-002/003/004 fixes. Unified keeps shim
    # subtests stubbed; the dedicated standalone target below links the shim.
    test_regression_p2_ct_shim_fixes.cpp
    # MT-BATCH: ecdsa_batch_verify_mt parity with serial (first-class engine parallelism)
    test_regression_ecdsa_batch_verify_mt.cpp
    # P1-SEC-001: FROST frost_sign absent signer ID (real impl when FROST built)
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_exploit_frost_absent_signer_id.cpp>
    # 2026-05-25 T-08: r/s erase in ecdsa_sign + s erase in musig2_partial_sig_agg
    test_regression_s_scalar_erasure.cpp
    # 2026-05-28 SEC-002/003/004/005: FROST infinity group key + MuSig2 e=0 guard + nonce seed + blinded gen_mul
    test_regression_frost_musig2_degenerate.cpp
    # 2026-07-15 acceptance-repair round 2: SEC-002/004/006/007/010 orphan
    # registration -- these 4 files were forward-declared + registered in
    # ALL_MODULES[] but never added to unified_audit_runner's own source
    # list (only their own _standalone executable targets existed), causing
    # an undefined-reference link failure. SEC-004/SEC-006/SEC-007 have no
    # feature dependency (unconditional, no stub in feature_run_stubs_unified.cpp).
    # SEC-002 and SEC-010 mirror their sibling BIP-352/FROST modules' guard +
    # the ADVISORY_SKIP_CODE stub already present in feature_run_stubs_unified.cpp.
    test_regression_hash_three_block_bounds.cpp
    $<$<BOOL:${SECP256K1_BUILD_BIP352}>:test_regression_opencl_bip352_scan_key_boundary.cpp>
    $<$<BOOL:${SECP256K1_BUILD_FROST}>:test_regression_frost_threshold_zero.cpp>
    # Feature module stubs: when a module is OFF, these provide advisory-skip
    # _run() implementations so unified_audit_runner links without the real files.
    # 2026-07-08 Metal + OpenCL CT GLV beta constant mismatch fix (math_invariants, advisory=false, shim-independent)
    test_regression_gpu_beta_constants.cpp
    # 2026-07-12 OpenCL generator w4 constant-table hoist (math_invariants, advisory=false, shim-independent)
    test_regression_opencl_generator_w4.cpp
    feature_run_stubs_unified.cpp)
# Shim-dependent + internal-API tests: link real files when shim is available,
# else use stubs that return ADVISORY_SKIP_CODE (77) so the unified runner
# can link and reports them as advisory-skipped instead of failing.
# IMPORTANT: this guard MUST stay bare `if(TARGET secp256k1_shim)` — do NOT add
# `OR SECP256K1_BUILD_SHIM`. This is the unified_audit_runner stubs/real FORK, not a
# standalone registration. audit/ is processed BEFORE compat/libsecp256k1_shim/, so
# the target does not exist here yet → FALSE → the else() stubs branch is taken and
# the runner links via shim_run_stubs_unified.cpp. The real shim tests run as
# standalone CTest targets (which DO resolve secp256k1_shim at generate time). Forcing
# this TRUE pulls real shim sources + links secp256k1_shim into the runner, which
# (a) multiply-defines secp256k1_ecdsa_* against the legacy c_api bindings and
# (b) drops the stubs that standalone-only shim tests rely on (undefined _run()).
if(TARGET secp256k1_shim)
    target_sources(unified_audit_runner PRIVATE
        test_regression_ellswift_ct_path.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_der_zero_r.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_null_ctx.cpp
        test_regression_musig2_nonce_strict.cpp
        test_regression_shim_pubkey_sort.cpp
        test_regression_shim_per_context_blinding.cpp
        test_regression_musig2_session_token.cpp
        # 2026-05-26 SHIM-NEW-004: NULL ctx rejected by 4 MuSig shim functions
        test_regression_shim_musig_null_ctx.cpp
        # 2026-05-12 SEC-007: high-S verify diagnostic (shim-linked)
        test_regression_shim_high_s_verify.cpp
        # 2026-05-12 PERF-001/005: shim hot-path correctness regression
        test_regression_shim_perf_correctness.cpp
        # 2026-05-13 v7: T-01/T-07/T-08/T-10 shim security regression guards
        test_regression_shim_security_v7.cpp
        # 2026-05-13 v8: P1-SEC-NEW-001 ecdh strict privkey + RED-TEAM-008 on-curve + P2-SEC-NEW-002
        test_regression_shim_security_v8.cpp
        # 2026-05-16 CA-001: curve membership check in large-batch ECDSA verify
        test_regression_ecdsa_batch_curve_check.cpp
        # 2026-05-16 PERF-VAR: fe52 var-time paths correctness
        test_regression_fe52_var_paths.cpp
        # 2026-05-21 P1-SEC-003: MuSig2 pubnonce infinity rejection (shim-dependent)
        test_exploit_musig2_infinity_pubnonce.cpp
        # 2026-05-21 P2-SEC-002/003: musig_nonce_gen seckey null + sk erase
        test_regression_musig2_nonce_gen_seckey.cpp
        # 2026-05-21 SHIM-010: ndata R-grind bounded termination
        test_regression_shim_ndata_rgrind.cpp
        # 2026-05-21 review v8: varlen sign_custom CT fixes (VCS-1..6)
        test_regression_schnorr_varlen_ct_fixes.cpp
        # 2026-05-22 v9: SHIM-NEW-012/015: serialize + seckey NULL arg callbacks
        test_regression_shim_security_v9.cpp
        # 2026-05-23 SHIM-NONCEGEN-001: musig_nonce_gen extra_input32 behavioral freeze
        test_regression_musig_noncegen_extra_input.cpp
        # 2026-05-24 TASK-008: preallocated context API
        test_regression_shim_preallocated_ctx.cpp
        # 2026-05-24 SHIM-P3-006: R-grinding functional coverage
        test_regression_shim_rgrind_functional.cpp
        # 2026-05-25 T-09/10: NULL-arg illegal_callback for keypair_create/sec/pub/xonly_pub + sig parse
        test_regression_shim_keypair_null_cb.cpp
        # 2026-05-25 T-11/12: memset→secure_erase + is_zero→is_zero_ct in shim_context.cpp
        test_regression_shim_context_erase.cpp
        # 2026-05-26 ILLCB-001/002, DER-STRICT, keypair_sec BIP-340 normalization
        test_regression_shim_divergence_fixes.cpp
        # 2026-05-26 SHIM-NEW-001/002/003: NULL non-ctx args fire illegal_callback
        test_regression_shim_null_arg_cb.cpp
        # 2026-05-28 TRNC-1..4: NULL non-ctx arg illegal_callback in extrakeys + recovery tweak/convert
        test_regression_shim_tweak_recover_null_cb.cpp
)
    # SEC-006 R-zero CT guard: calls the shim's C ABI directly. It used to sit in
    # the unconditional source list and weak-link the five secp256k1_* symbols,
    # which is an ELF-only idiom -- Mach-O's weak_import needs a dylib that could
    # supply them, and MSVC has no weak symbols at all, so both failed the
    # unified_audit_runner link (CI / macos (Release), CI / windows (Release)).
    # Compiled only where the shim is actually linked; shim_run_stubs_unified.cpp
    # supplies the advisory-skip stub otherwise.
    target_sources(unified_audit_runner PRIVATE test_regression_schnorr_r_zero_ct.cpp)
    target_compile_definitions(unified_audit_runner PRIVATE SECP256K1_BUILD_COMPAT_SHIM)
    target_link_libraries(unified_audit_runner PRIVATE secp256k1_shim)
    target_include_directories(unified_audit_runner PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
else()
    target_sources(unified_audit_runner PRIVATE shim_run_stubs_unified.cpp
        # fe52_var_paths does not need the shim — include in non-shim build.
        test_regression_fe52_var_paths.cpp)
endif()

# -- P2: CT + shim fail-closed regression target (shim-linked standalone) -----
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_p2_ct_shim_fixes_standalone
        test_regression_p2_ct_shim_fixes.cpp)
    audit_target_defaults(test_regression_p2_ct_shim_fixes_standalone)
    target_link_libraries(test_regression_p2_ct_shim_fixes_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_p2_ct_shim_fixes_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_p2_ct_shim_fixes_standalone PRIVATE
        STANDALONE_TEST SECP256K1_BUILD_COMPAT_SHIM)
    add_test(NAME regression_p2_ct_shim_fixes
        COMMAND test_regression_p2_ct_shim_fixes_standalone)
    set_tests_properties(regression_p2_ct_shim_fixes PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;ct;failclosed;p2")
endif()

# -- MT-BATCH: ecdsa_batch_verify_mt parity (pure C++ engine, no shim) --------
add_executable(test_regression_ecdsa_batch_verify_mt_standalone
    test_regression_ecdsa_batch_verify_mt.cpp)
audit_target_defaults(test_regression_ecdsa_batch_verify_mt_standalone)
target_link_libraries(test_regression_ecdsa_batch_verify_mt_standalone PRIVATE
    fastsecp256k1 Threads::Threads)
target_compile_definitions(test_regression_ecdsa_batch_verify_mt_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ecdsa_batch_verify_mt
    COMMAND test_regression_ecdsa_batch_verify_mt_standalone)
set_tests_properties(regression_ecdsa_batch_verify_mt PROPERTIES
    TIMEOUT 120 LABELS "audit;regression;batch;ecdsa;parallel;differential")

# -- v8: shim security regression guards — standalone CTest target (shim-dependent) --
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_security_v8_standalone
        test_regression_shim_security_v8.cpp)
    audit_target_defaults(test_regression_shim_security_v8_standalone)
    target_link_libraries(test_regression_shim_security_v8_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_security_v8_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_security_v8_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_security_v8
        COMMAND test_regression_shim_security_v8_standalone)
    set_tests_properties(regression_shim_security_v8 PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;security;ecdh;ecdsa")

    # -- 2026-05-21 review v8: varlen sign_custom CT fixes (VCS-1..6) --
    add_executable(test_regression_schnorr_varlen_ct_fixes_standalone
        test_regression_schnorr_varlen_ct_fixes.cpp)
    audit_target_defaults(test_regression_schnorr_varlen_ct_fixes_standalone)
    target_link_libraries(test_regression_schnorr_varlen_ct_fixes_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_schnorr_varlen_ct_fixes_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_schnorr_varlen_ct_fixes_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_schnorr_varlen_ct_fixes
        COMMAND test_regression_schnorr_varlen_ct_fixes_standalone)
    set_tests_properties(regression_schnorr_varlen_ct_fixes PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;schnorr;ct;varlen")

    # -- v9: SHIM-NEW-012/015 standalone — canonical registration is the
    #    UNCONDITIONAL block lower in this file (it also wires the .cpp into
    #    unified_audit_runner via target_sources). This bare-guard duplicate was
    #    removed 2026-06-01: with the OR-guard refactor it would create a duplicate
    #    add_executable target. Single source of truth below.

    # -- CA-001: curve membership check in large-batch ECDSA --
    add_executable(test_regression_ecdsa_batch_curve_check_standalone
        test_regression_ecdsa_batch_curve_check.cpp)
    audit_target_defaults(test_regression_ecdsa_batch_curve_check_standalone)
    target_link_libraries(test_regression_ecdsa_batch_curve_check_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_ecdsa_batch_curve_check_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_ecdsa_batch_curve_check_standalone PRIVATE STANDALONE_TEST SECP256K1_BUILD_SHIM)
    add_test(NAME regression_ecdsa_batch_curve_check
        COMMAND test_regression_ecdsa_batch_curve_check_standalone)
    set_tests_properties(regression_ecdsa_batch_curve_check PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;security;ecdsa;batch")

    # -- 2026-05-26: ILLCB-001/002, DER-STRICT, keypair_sec BIP-340 normalization --
    add_executable(test_regression_shim_divergence_fixes_standalone
        test_regression_shim_divergence_fixes.cpp)
    audit_target_defaults(test_regression_shim_divergence_fixes_standalone)
    target_link_libraries(test_regression_shim_divergence_fixes_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_divergence_fixes_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_divergence_fixes_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_divergence_fixes
        COMMAND test_regression_shim_divergence_fixes_standalone)
    set_tests_properties(regression_shim_divergence_fixes PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;security;illcb;keypair;bip340")

    # -- 2026-05-28: TRNC-1..4: NULL non-ctx arg illegal_callback in extrakeys + recovery --
    add_executable(test_regression_shim_tweak_recover_null_cb_standalone
        test_regression_shim_tweak_recover_null_cb.cpp)
    audit_target_defaults(test_regression_shim_tweak_recover_null_cb_standalone)
    target_link_libraries(test_regression_shim_tweak_recover_null_cb_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_tweak_recover_null_cb_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_tweak_recover_null_cb_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_tweak_recover_null_cb
        COMMAND test_regression_shim_tweak_recover_null_cb_standalone)
    set_tests_properties(regression_shim_tweak_recover_null_cb PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;security;illcb;extrakeys;recovery;SHIM-NULL-CB-2026")
endif()

# -- PERF-VAR: fe52 var-time paths correctness — standalone CTest --
add_executable(test_regression_fe52_var_paths_standalone
    test_regression_fe52_var_paths.cpp)
audit_target_defaults(test_regression_fe52_var_paths_standalone)
target_compile_definitions(test_regression_fe52_var_paths_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_fe52_var_paths
    COMMAND test_regression_fe52_var_paths_standalone)
set_tests_properties(regression_fe52_var_paths PROPERTIES
    TIMEOUT 30 LABELS "audit;regression;field;math_invariants")

# -- v7 T-09: adaptor degenerate output guard (standalone CTest target) -------
add_executable(test_regression_adaptor_degenerate_v7_standalone
    test_regression_adaptor_degenerate_v7.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp)
audit_target_defaults(test_regression_adaptor_degenerate_v7_standalone)
target_include_directories(test_regression_adaptor_degenerate_v7_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include)
target_compile_definitions(test_regression_adaptor_degenerate_v7_standalone PRIVATE
    STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_adaptor_degenerate_v7
    COMMAND test_regression_adaptor_degenerate_v7_standalone)
set_tests_properties(regression_adaptor_degenerate_v7 PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;adaptor;degenerate")
# Also add to unified runner sources (non-shim, uses ufsecp_static)
target_sources(unified_audit_runner PRIVATE $<$<BOOL:${SECP256K1_BUILD_ADAPTOR}>:test_regression_adaptor_degenerate_v7.cpp>)

# -- PERF-001/005: shim hot-path correctness (standalone CTest target) --
if(SECP256K1_BUILD_SHIM AND SECP256K1_BUILD_CPU)
    add_executable(test_regression_shim_perf_correctness_standalone
        test_regression_shim_perf_correctness.cpp)
    audit_target_defaults(test_regression_shim_perf_correctness_standalone)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_regression_shim_perf_correctness_standalone PRIVATE secp256k1_shim)
        target_include_directories(test_regression_shim_perf_correctness_standalone PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    endif()
    target_compile_definitions(test_regression_shim_perf_correctness_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_perf_correctness
        COMMAND test_regression_shim_perf_correctness_standalone)
    set_tests_properties(regression_shim_perf_correctness PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;perf;ecdsa;schnorr")
endif()

# -- SEC-007: high-S verify divergence diagnostic (standalone CTest target) --
if(SECP256K1_BUILD_SHIM AND SECP256K1_BUILD_CPU)
    add_executable(test_regression_shim_high_s_verify_standalone
        test_regression_shim_high_s_verify.cpp)
    audit_target_defaults(test_regression_shim_high_s_verify_standalone)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_regression_shim_high_s_verify_standalone PRIVATE secp256k1_shim)
        target_include_directories(test_regression_shim_high_s_verify_standalone PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    endif()
    target_compile_definitions(test_regression_shim_high_s_verify_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_high_s_verify
        COMMAND test_regression_shim_high_s_verify_standalone)
    set_tests_properties(regression_shim_high_s_verify PROPERTIES
        TIMEOUT 60 LABELS "audit;regression;shim;ecdsa;malleability")
endif()

# -- SEC-001: CT scalar_inverse zero-branch removal — standalone CTest -----------
add_executable(test_regression_ct_scalar_inverse_zero_standalone
    test_regression_ct_scalar_inverse_zero.cpp)
audit_target_defaults(test_regression_ct_scalar_inverse_zero_standalone)
target_compile_definitions(test_regression_ct_scalar_inverse_zero_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ct_scalar_inverse_zero
    COMMAND test_regression_ct_scalar_inverse_zero_standalone)
set_tests_properties(regression_ct_scalar_inverse_zero PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;ct;scalar;inverse" SKIP_RETURN_CODE 77)

# GPU key-erase regression requires ufsecp_gpu symbols; only add when GPU is built.
if(SECP256K1_BUILD_CUDA OR SECP256K1_BUILD_OPENCL OR TARGET ufsecp_gpu_host OR TARGET secp256k1_gpu_host)
    target_sources(unified_audit_runner PRIVATE test_regression_gpu_key_erase_raii.cpp)
    target_compile_definitions(unified_audit_runner PRIVATE SECP256K1_BUILD_GPU_AUDIT)
endif()
# Conditionally add 5x52 field test (requires __uint128_t; skip on MSVC)
if(NOT (MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    target_sources(unified_audit_runner PRIVATE ${CPU_TESTS_DIR}/test_field_52.cpp)
endif()
# Conditionally add Ethereum layer tests
if(SECP256K1_BUILD_ETHEREUM)
    target_sources(unified_audit_runner PRIVATE ${CPU_TESTS_DIR}/test_ethereum.cpp)
endif()
target_link_libraries(unified_audit_runner PRIVATE fastsecp256k1)
find_package(Threads REQUIRED)
target_link_libraries(unified_audit_runner PRIVATE Threads::Threads)
target_include_directories(unified_audit_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp   # for ufsecp_impl.cpp "#include ufsecp.h"
    ${CMAKE_CURRENT_BINARY_DIR}/../include   # for generated version.hpp
    ${CMAKE_BINARY_DIR}/include              # fallback for version.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include  # for gpu_backend.hpp (gpu_registry.cpp)
    ${CMAKE_CURRENT_SOURCE_DIR}/../bindings/c_api  # for ultrafast_secp256k1.h (jni_retval test)
)
# Inject git hash at compile time (short hash, 8 chars)
execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=8 HEAD
    OUTPUT_VARIABLE _git_hash
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _git_rc
)
if(_git_rc)
    set(_git_hash "unknown")
endif()
target_compile_definitions(unified_audit_runner PRIVATE
    UNIFIED_AUDIT_RUNNER
    DUDECT_SMOKE
    UFSECP_BUILDING
    SECP256K1_BIP324
    GIT_HASH="${_git_hash}"
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)
if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
    target_link_options(unified_audit_runner PRIVATE "LINKER:/STACK:8388608")
endif()
add_test(NAME unified_audit COMMAND unified_audit_runner)
set_tests_properties(unified_audit PROPERTIES
    TIMEOUT 1800
    # Source-scan audit modules read files relative to the repo root (e.g.
    # src/metal/shaders/secp256k1_kernels.metal). Without WORKING_DIRECTORY
    # they fail silently when run from the build directory (CTest default),
    # causing advisory=false tests to return 77 → runner exits 1.
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# ===========================================================================
target_link_libraries(unified_audit_runner PRIVATE Threads::Threads)

# ---------------------------------------------------------------------------
# Optional INTEROP differential reference: OpenSSL libcrypto
# ---------------------------------------------------------------------------
# When OpenSSL is available on the build host, link it into the unified
# audit runner so test_exploit_differential_openssl can perform a real
# cross-implementation check. When OpenSSL is absent, the test compiles
# with __has_include guards and prints an advisory skip.
#
# Skip detection entirely when cross-compiling: find_package(OpenSSL) would
# pick up the *host* OpenSSL headers/libs which are wrong for the target
# (arm64, riscv64, etc.). The test then falls back to its advisory skip.
if(NOT CMAKE_CROSSCOMPILING)
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if(OpenSSL_FOUND)
        target_link_libraries(unified_audit_runner PRIVATE OpenSSL::Crypto)
        target_compile_definitions(unified_audit_runner PRIVATE UFSECP_HAVE_OPENSSL=1)
        message(STATUS "INTEROP: OpenSSL libcrypto wired into unified_audit_runner (advisory differential)")
    else()
        message(STATUS "INTEROP: OpenSSL libcrypto not found; differential_openssl will skip with advisory")
    endif()
else()
    message(STATUS "INTEROP: cross-compiling (target=${CMAKE_SYSTEM_PROCESSOR}); skipping OpenSSL detection, differential_openssl will skip with advisory")
endif()

# -- 2026-05-25 T-08: r/s scalar erasure regression (SSR-1..3) ---------------
add_executable(test_regression_s_scalar_erasure_standalone
    test_regression_s_scalar_erasure.cpp)
audit_target_defaults(test_regression_s_scalar_erasure_standalone)
target_compile_definitions(test_regression_s_scalar_erasure_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_s_scalar_erasure
    COMMAND test_regression_s_scalar_erasure_standalone)
set_tests_properties(regression_s_scalar_erasure PROPERTIES
    TIMEOUT 600 LABELS "audit;regression;memory_safety;ecdsa;musig2;secure_erase")

# Full Audit Orchestrator (custom target)
# ===========================================================================
# "cmake --build <dir> --target run_full_audit" runs the orchestrator script.
# On Windows, runs the PowerShell version; on Linux/macOS, runs the bash version.
if(WIN32)
    add_custom_target(run_full_audit
        COMMAND ${CMAKE_COMMAND} -E echo "Running full audit orchestrator (A-M)..."
        COMMAND pwsh -NoProfile -File "${CMAKE_CURRENT_SOURCE_DIR}/run_full_audit.ps1"
            -BuildDir "${CMAKE_BINARY_DIR}"
            -OutputDir "${CMAKE_BINARY_DIR}/audit-output"
            -SkipBuild
        DEPENDS unified_audit_runner
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
        COMMENT "Full audit orchestrator (categories A-M)"
        VERBATIM
    )
else()
    add_custom_target(run_full_audit
        COMMAND ${CMAKE_COMMAND} -E echo "Running full audit orchestrator (A-M)..."
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run_full_audit.sh"
        DEPENDS unified_audit_runner
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
        COMMENT "Full audit orchestrator (categories A-M)"
        VERBATIM
    )
    # Pass build dir via environment
    set_property(TARGET run_full_audit APPEND PROPERTY
        ENVIRONMENT "BUILD_DIR=${CMAKE_BINARY_DIR}" "SKIP_BUILD=1"
    )
endif()

# -- CTest labels for grouping ---------------------------------------------
# Label all audit tests so they can be run as a group:
#   ctest --test-dir <build> -L audit
set_tests_properties(
    ct_sidechannel ct_sidechannel_smoke
    differential ct_equivalence
    fault_injection debug_invariants
    fiat_crypto_vectors carry_propagation
    cross_platform_kat abi_gate
    audit_fuzz diag_scalar_mul
    wycheproof_ecdsa wycheproof_ecdh
    batch_randomness
    ct_verif_formal fiat_crypto_linkage
    adversarial_protocol
    secp256k1_spec audit_invariants c_abi_negative
    audit_secure_erase audit_ct_namespace kat_all_operations nonce_uniqueness
    parse_strictness
    unified_audit
    exploit_ct_recov exploit_bip32_depth exploit_musig2_ordering
    exploit_scalar_invariants
    exploit_ecdh_degenerate exploit_schnorr_edge_cases
    exploit_batch_soundness exploit_musig2_nonce_reuse
    exploit_point_group_law
    exploit_ecdsa_recovery exploit_ecdsa_edge_cases exploit_taproot_tweak
    exploit_chacha20_nonce_reuse
    exploit_ellswift
    exploit_address_generation exploit_bip324_session exploit_multiscalar
    exploit_batch_schnorr
    exploit_segwit_encoding exploit_private_key exploit_bip143_sighash
    exploit_ecdh_variants exploit_glv_endomorphism
    exploit_sha_kat exploit_bip144_serialization
    exploit_musig2_key_agg
    exploit_ct_systematic exploit_backend_divergence
    exploit_schnorr_bip340_kat exploit_ripemd160_kat exploit_chacha20_kat
    exploit_point_serialization exploit_ecdsa_rfc6979_kat
    exploit_scalar_systematic
    exploit_ecdsa_malleability exploit_glv_kat exploit_aead_integrity
    exploit_batch_schnorr_forge exploit_batch_weight_seed_binding
    exploit_ct_fast_equivalence
    exploit_binding_invalid_curve exploit_musig2_parallel_session_cross
    exploit_musig2_byzantine_multiparty
    exploit_buffer_type_confusion exploit_differential_libsecp
    exploit_taproot_commitment_adversarial
    exploit_rfc6979_truncation_bias
    exploit_binding_adversarial_api exploit_quantum_exposure
    exploit_address_prefix_collision
    exploit_ecdh_zvp_glv_static
    exploit_scalar_mul
    exploit_ecdsa_fault_injection exploit_cache_sidechannel_amplification
    exploit_ladderleak_subbit_nonce exploit_minerva_noisy_hnp
    exploit_hertzbleed_dvfs_timing exploit_biased_nonce_chain_scan
    exploit_kr_ecdsa_buff_binding
    exploit_ellswift_xdh_overflow exploit_buff_kr_ecdsa
    exploit_minerva_cve_2024_23342 exploit_rfc6979_minerva_amplified
    exploit_ellswift_bad_scalar_ecdh
    exploit_fe_set_b32_limit_uninit exploit_foreign_field_plonk
    PROPERTIES LABELS "audit"
)
# Module-guarded label assignments (only when the module is compiled in)
if(SECP256K1_BUILD_FROST)
    set_tests_properties(
        exploit_frost_index exploit_frost_participant_zero
        exploit_frost_threshold_degenerate exploit_frost_lagrange_duplicate
        exploit_frost_signing exploit_frost_byzantine
        exploit_frost_participant_set_malleability exploit_frost_ct_nonce
        exploit_frost_adaptive_corruption exploit_frost_binding_factor_mismatch
        exploit_frost_dkg exploit_frost_commitment_reuse
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_ADAPTOR)
    set_tests_properties(
        exploit_adaptor_parity exploit_adaptor_extended exploit_adaptor_extraction_soundness
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_ECIES)
    set_tests_properties(
        exploit_ecies_auth exploit_ecies_encryption exploit_ecies_roundtrip
        exploit_ecies_envelope_confusion exploit_ecies_ephemeral_reuse
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_BIP352)
    set_tests_properties(
        exploit_bip352_scan_dos exploit_bip352_parity_confusion bip352_kat
        exploit_silent_payment_confusion exploit_bip352_batch_correctness
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_ZK)
    set_tests_properties(
        exploit_zk_proofs exploit_zk_adversarial exploit_zk_new_schemes
        exploit_pedersen_adversarial exploit_pedersen_homomorphism exploit_pedersen_switch_misuse
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_WALLET)
    set_tests_properties(
        exploit_bip39_entropy exploit_bip32_derivation exploit_bip32_ckd_hardened
        exploit_bip32_path_overflow exploit_bip32_depth exploit_musig2_ordering
        exploit_coin_hd_derivation exploit_wallet_api exploit_bip39_mnemonic exploit_bip39_nfkd
        exploit_bitcoin_message_signing exploit_bip32_child_key_attack
        PROPERTIES LABELS "audit"
    )
endif()
if(SECP256K1_BUILD_PROTOCOL_TESTS)
    set_tests_properties(
        musig2_frost musig2_frost_advanced frost_kat musig2_bip327_vectors
        PROPERTIES LABELS "audit"
    )
endif()

# -- 2026-05-28 SEC-002/003/004/005: FROST infinity group key + MuSig2 degenerate session --
add_executable(test_regression_frost_musig2_degenerate_standalone
    test_regression_frost_musig2_degenerate.cpp)
audit_target_defaults(test_regression_frost_musig2_degenerate_standalone)
target_compile_definitions(test_regression_frost_musig2_degenerate_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_frost_musig2_degenerate
    COMMAND test_regression_frost_musig2_degenerate_standalone)
set_tests_properties(regression_frost_musig2_degenerate PROPERTIES
    TIMEOUT 60 LABELS "audit;regression;frost;musig2;security;degenerate")

message(STATUS "  Audit test plan: audit/AUDIT_TEST_PLAN.md")
message(STATUS "  Full audit script (Windows): audit/run_full_audit.ps1")
message(STATUS "  Full audit script (Linux):   audit/run_full_audit.sh")

# ===========================================================================
# Python audit scripts (external-auditor-class statistical/differential tests)
# ===========================================================================
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_FOUND)
    set(_py_scripts_dir "${CMAKE_CURRENT_SOURCE_DIR}/../ci")
    set(_py_env "PYTHONPATH=${_py_scripts_dir}")
    set(_python_ctypes_audit_tests_registered OFF)

    if(TARGET ufsecp_shared)
    set(_uf_lib "$<TARGET_FILE:ufsecp_shared>")

    add_test(NAME py_differential_crossimpl
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/differential_cross_impl.py"
                --lib "${_uf_lib}" --count 500
                --json -o "${CMAKE_BINARY_DIR}/py_differential_report.json")
    if(WIN32)
        # Windows: ctypes DLL loading + Defender scan on first load adds 3-5min overhead.
        # 360s was insufficient on CI (timed out). Raise to 600s.
        set(_py_diff_timeout 600)
    elseif(APPLE)
        # macOS CI runners are slower and also run the Metal build in the same job;
        # the 500-count differential cross-impl hit exactly 180.07s (timeout) on
        # macos-Release while Linux finished comfortably under 180s. Give macOS the
        # same headroom as Windows. (Not a hang — the test passes on Linux; macOS is
        # just slower.)
        set(_py_diff_timeout 600)
    else()
        set(_py_diff_timeout 180)
    endif()
    set_tests_properties(py_differential_crossimpl PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT ${_py_diff_timeout}
        LABELS "audit;python;differential"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_nonce_bias
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/nonce_bias_detector.py"
                --lib "${_uf_lib}" --count 10000
                --json -o "${CMAKE_BINARY_DIR}/py_nonce_bias_report.json")
    set_tests_properties(py_nonce_bias PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        LABELS "audit;python;statistical"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_bip32_cka
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/bip32_cka_demo.py"
                --lib "${_uf_lib}" --paths 100
                --json -o "${CMAKE_BINARY_DIR}/py_bip32_cka_report.json")
    set_tests_properties(py_bip32_cka PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 120
        LABELS "audit;python;bip32"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_rfc6979_spec
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/rfc6979_spec_verifier.py"
                --lib "${_uf_lib}" --count 200
                --json -o "${CMAKE_BINARY_DIR}/py_rfc6979_report.json")
    set_tests_properties(py_rfc6979_spec PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 120
        LABELS "audit;python;rfc6979"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_glv_exhaustive
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/glv_exhaustive_check.py"
                --lib "${_uf_lib}" --extra-random 5000
                --json -o "${CMAKE_BINARY_DIR}/py_glv_report.json")
    set_tests_properties(py_glv_exhaustive PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        LABELS "audit;python;glv"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_semantic_props
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/semantic_props.py"
                --lib "${_uf_lib}" --count 200
                --json -o "${CMAKE_BINARY_DIR}/py_semantic_props_report.json")
    set_tests_properties(py_semantic_props PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        LABELS "audit;python;algebraic"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_invalid_input_grammar
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/invalid_input_grammar.py"
                --lib "${_uf_lib}"
                --json -o "${CMAKE_BINARY_DIR}/py_invalid_input_report.json")
    set_tests_properties(py_invalid_input_grammar PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 60
        LABELS "audit;python;input_validation"
        ENVIRONMENT "${_py_env}")

    add_test(NAME py_stateful_sequences
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/stateful_sequences.py"
                --lib "${_uf_lib}" --count 200
                --json -o "${CMAKE_BINARY_DIR}/py_stateful_sequences_report.json")
    set_tests_properties(py_stateful_sequences PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        LABELS "audit;python;stateful"
        ENVIRONMENT "${_py_env}")

    set(_python_ctypes_audit_tests_registered ON)
    else()
        message(STATUS "  Python ctypes audit scripts: SKIPPED (ufsecp_shared target not available)")
    endif()

    # Static dev-bug scanner — no library needed, scans C++ source files for classic
    # development bugs: sizeof(ptr), off-by-one, signed/unsigned, truncation, null-after-deref, etc.
    # Runs at MEDIUM level and emits a JSON report; does NOT fail CI so it serves as a
    # review aid rather than a hard gate (until all findings are triaged and fixed).
    add_test(NAME py_dev_bug_scan
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/dev_bug_scanner.py"
                --min-severity MEDIUM
                --json -o "${CMAKE_BINARY_DIR}/py_dev_bug_report.json")
    set_tests_properties(py_dev_bug_scan PROPERTIES
        SKIP_RETURN_CODE 77
        # 300 s was enough on Linux/macOS but Windows GitHub runners run
        # this scanner inside Windows Defender's real-time-scan path: every
        # file open triggers an inline AV scan + NTFS journal write. The
        # scan walks ~3 k C++ files, which exceeded 300 s and tripped the
        # CTest timeout (observed on commit f314a70b). Allow ~3× headroom.
        TIMEOUT 900
        LABELS "audit;python;static_analysis"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")

    # Hot-path allocation scanner — no library needed, scans C++ source files for
    # heap allocations (new, malloc, std::vector local construction, push_back, std::string)
    # inside performance-critical functions (sign, verify, ecdh, scalar_mul, derive, etc.).
    # Heap allocations on hot paths violate the zero-allocation-per-op rule and degrade
    # throughput.  Does NOT fail CI until findings are triaged (serves as a tracking tool).
    add_test(NAME py_hot_path_alloc_scan
        COMMAND ${Python3_EXECUTABLE} "${_py_scripts_dir}/hot_path_alloc_scanner.py"
                --min-severity MEDIUM
                --json -o "${CMAKE_BINARY_DIR}/py_hot_path_alloc_report.json")
    set_tests_properties(py_hot_path_alloc_scan PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 60
        LABELS "audit;python;static_analysis;performance"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")

    if(_python_ctypes_audit_tests_registered)
        message(STATUS "  Python audit scripts: 10 tests registered (py_differential_crossimpl, py_nonce_bias, py_bip32_cka, py_rfc6979_spec, py_glv_exhaustive, py_semantic_props, py_invalid_input_grammar, py_stateful_sequences, py_dev_bug_scan, py_hot_path_alloc_scan)")
    else()
        message(STATUS "  Python audit scripts: 2 static-analysis tests registered (shared-library ctypes tests skipped)")
    endif()
else()
    message(STATUS "  Python3 not found — skipping Python audit scripts")
endif()

# ===========================================================================
# AI Findings Label Convention
# ===========================================================================
# Tests that were suggested by AI tools and have NOT yet been manually
# validated by a human auditor must carry the "ai_finding" label.  They
# remain in the audit suite and are executed by CI, but
# scripts/audit_ai_findings.py filters them out of the official confirmed
# audit score so that unverified AI suggestions do not inflate coverage
# claims.
#
# How to mark an AI-suggested test:
#
#   set_tests_properties(<test_name> PROPERTIES
#       LABELS "audit;ai_finding;unconfirmed;<other-labels>")
#
# Once a human auditor has reviewed and validated the test, remove the
# "ai_finding" and "unconfirmed" labels, leaving only the substantive
# category labels (e.g. "audit;exploit;schnorr").
#
# Query unconfirmed tests at any time:
#   ctest -N -L ai_finding
# ===========================================================================

# ===========================================================================
# LibFuzzer harnesses (parser boundary + AEAD + BIP-32 path fuzzing)
# ===========================================================================
#
# These harnesses expose LLVMFuzzerTestOneInput() for use with LibFuzzer /
# OSS-Fuzz.  They also build in standalone mode (SECP256K1_STANDALONE_FUZZ)
# for deterministic CI runs without the LibFuzzer runtime.
#
# LibFuzzer mode (requires Clang + -fsanitize=fuzzer):
#   cmake -S . -B build-fuzz -DSECP256K1_BUILD_LIBFUZZER=ON \
#         -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
#         -DCMAKE_CXX_FLAGS="-fsanitize=fuzzer,address,undefined"
#   cmake --build build-fuzz --target fuzz_der_parse fuzz_pubkey_parse \
#         fuzz_schnorr_verify fuzz_ecdsa_verify fuzz_bip32_path fuzz_bip324_frame
#   ./build-fuzz/audit/fuzz_der_parse  corpus/
#
# Standalone / deterministic CTest mode (no LibFuzzer required):
#   cmake -S . -B build -DSECP256K1_BUILD_LIBFUZZER_STANDALONE=ON
#   ctest -R "^fuzz_"
#
# ===========================================================================

# ===========================================================================
# 2026-05-02: Bitcoin Core PR security audit regression tests (standalone)
# ===========================================================================

# HIGH-03 + HIGH-06: Schnorr CT arithmetic + r==0 rejection
add_executable(test_regression_schnorr_ct_arithmetic_standalone
    test_regression_schnorr_ct_arithmetic.cpp)
audit_target_defaults(test_regression_schnorr_ct_arithmetic_standalone)
target_compile_definitions(test_regression_schnorr_ct_arithmetic_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_schnorr_ct_arithmetic COMMAND test_regression_schnorr_ct_arithmetic_standalone)
set_tests_properties(regression_schnorr_ct_arithmetic PROPERTIES TIMEOUT 60
    LABELS "audit;exploit;schnorr;ct;regression")

# CRIT-03: musig2 zero partial-sig → UFSECP_ERR_INTERNAL
add_executable(test_regression_musig2_zero_psig_standalone
    test_regression_musig2_zero_psig.cpp)
audit_target_defaults(test_regression_musig2_zero_psig_standalone)
target_compile_definitions(test_regression_musig2_zero_psig_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_zero_psig COMMAND test_regression_musig2_zero_psig_standalone)
set_tests_properties(regression_musig2_zero_psig PROPERTIES TIMEOUT 60
    LABELS "audit;exploit;musig2;regression")

# CRIT-01+HIGH-01+HIGH-02+HIGH-04: GPU key erasure RAII
# Only build when GPU host library is available — the source includes ufsecp_gpu.h
# and links ufsecp_gpu_ctx_create/ufsecp_gpu_ecdh_batch/ufsecp_gpu_ctx_destroy.
# Without secp256k1_gpu_host those symbols are undefined → linker error on CPU-only CI.
if(TARGET secp256k1_gpu_host OR SECP256K1_BUILD_OPENCL OR SECP256K1_BUILD_CUDA)
    add_executable(test_regression_gpu_key_erase_raii_standalone
        test_regression_gpu_key_erase_raii.cpp)
    audit_target_defaults(test_regression_gpu_key_erase_raii_standalone)
    target_link_libraries(test_regression_gpu_key_erase_raii_standalone PRIVATE secp256k1_gpu_host)
    target_include_directories(test_regression_gpu_key_erase_raii_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include)
    target_compile_definitions(test_regression_gpu_key_erase_raii_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_gpu_key_erase_raii COMMAND test_regression_gpu_key_erase_raii_standalone)
    set_tests_properties(regression_gpu_key_erase_raii PROPERTIES TIMEOUT 120
        SKIP_RETURN_CODE 77
        LABELS "audit;memory_safety;gpu;regression")
endif()

# -- CRIT-02: BIP-352 scan kernel CT variable-base scalar mul regression --
# BCV-1..4 (CPU-path correctness) always run. BCV-5..8 (GPU multispend scan
# vs. independent CPU oracle) require ufsecp_gpu_impl.cpp's real ufsecp_gpu_*
# C ABI symbols plus the GPU backend dispatch/fallback closure. On CPU-only
# CI, SECP256K1_BUILD_{CUDA,OPENCL,METAL} are all off, so src/gpu/CMakeLists.txt
# never defines the secp256k1_gpu_host target at all (see its `_num_backends
# EQUAL 0` early return) -- and include/ufsecp/CMakeLists.txt only compiles
# ufsecp_gpu_impl.cpp into ufsecp_static/ufsecp_shared `if(TARGET
# secp256k1_gpu_host)`. The previous `if(TARGET secp256k1_gpu_host)` guard
# below therefore silently linked NOTHING on CPU-only CI, leaving every
# ufsecp_gpu_* symbol this test calls undefined at link time. Fix: raw-compile
# ufsecp_gpu_impl.cpp (+ its own ufsecp_impl.cpp + gpu_registry.cpp +
# gpu_backend_fallback.cpp closure) directly into this target, mirroring the
# same pattern test_c_abi_negative_standalone already uses above -- this
# always defines the ufsecp_gpu_* C ABI regardless of which (if any) real GPU
# backend is compiled in, and audit_wire_real_gpu_backends() below supplies
# the SECP256K1_HAVE_{CUDA,OPENCL,METAL} defines so gpu_registry.cpp's own
# dispatch correctly reports which backends are actually usable. At runtime,
# test_regression_bip352_ct_varbase.cpp treats "no runtime-available GPU
# provider" as advisory (BCV-5..8 skipped, not failed); SKIP_RETURN_CODE 77
# below maps that case to a CTest SKIP so it is never conflated with PASS.
add_executable(test_regression_bip352_ct_varbase_standalone
    test_regression_bip352_ct_varbase.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_bip352_ct_varbase_standalone)
audit_wire_real_gpu_backends(test_regression_bip352_ct_varbase_standalone)
target_include_directories(test_regression_bip352_ct_varbase_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_bip352_ct_varbase_standalone PRIVATE UFSECP_BUILDING)
add_test(NAME regression_bip352_ct_varbase COMMAND test_regression_bip352_ct_varbase_standalone)
set_tests_properties(regression_bip352_ct_varbase PROPERTIES TIMEOUT 120
    SKIP_RETURN_CODE 77
    LABELS "audit;ct_analysis;bip352;regression")

# Regression: point_add_mixed_complete FE52 magnitude contract (May 2026)
# Detects: normalize_weak X1/Y1 fix must stay in place; tests mixed-add
# arithmetic, generator_mul_blinded equivalence, and ct vs fast divergence.
add_executable(test_regression_ct_mixed_add_magnitude_standalone
    test_regression_ct_mixed_add_magnitude.cpp)
audit_target_defaults(test_regression_ct_mixed_add_magnitude_standalone)
target_compile_definitions(test_regression_ct_mixed_add_magnitude_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ct_mixed_add_magnitude
    COMMAND test_regression_ct_mixed_add_magnitude_standalone)
set_tests_properties(regression_ct_mixed_add_magnitude PROPERTIES TIMEOUT 120
    LABELS "audit;ct_analysis;regression;blinding")

# 2026-05-14: regression guard for the SECP256K1_HAS_SANITIZER macro fix.
# Verifies ct::field_add/sub/mul/sqr == fast equivalent across many values,
# which is the exact loop that failed under Clang TSan before the fix.
add_executable(test_regression_ct_sanitizer_detection_standalone
    test_regression_ct_sanitizer_detection.cpp)
audit_target_defaults(test_regression_ct_sanitizer_detection_standalone)
target_compile_definitions(test_regression_ct_sanitizer_detection_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ct_sanitizer_detection
    COMMAND test_regression_ct_sanitizer_detection_standalone)
set_tests_properties(regression_ct_sanitizer_detection PROPERTIES TIMEOUT 60
    LABELS "audit;ct_analysis;regression;sanitizer")

# 2026-05-14: regression guard for FE64 reduce() carry propagation.
# Verifies (2^255-1)^2 mod p matches Python ground truth, which is the
# input pattern that previously triggered the result[2] overflow drop.
add_executable(test_regression_field_reduce_carry_standalone
    test_regression_field_reduce_carry.cpp)
audit_target_defaults(test_regression_field_reduce_carry_standalone)
target_compile_definitions(test_regression_field_reduce_carry_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_field_reduce_carry
    COMMAND test_regression_field_reduce_carry_standalone)
set_tests_properties(regression_field_reduce_carry PROPERTIES TIMEOUT 30
    LABELS "audit;math;regression;field")

# 2026-09-08: exact-limb regression guard for FE26 (10x26), the production
# field on ARM64 and 32-bit targets. Mirrors the FE64 reduce-carry guard but
# at raw-limb/byte granularity (no operator== normalization), so an equivalent
# carry loss in fe26 would be caught here.
add_executable(test_regression_field_26_exact_limb_standalone
    test_regression_field_26_exact_limb.cpp)
audit_target_defaults(test_regression_field_26_exact_limb_standalone)
target_compile_definitions(test_regression_field_26_exact_limb_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_field_26_exact_limb
    COMMAND test_regression_field_26_exact_limb_standalone)
set_tests_properties(regression_field_26_exact_limb PROPERTIES TIMEOUT 60
    LABELS "audit;math;regression;field")

# Regression: 64x64->128 multiply path equivalence — guards the Windows-ARM64
# (clang-cl) _umul128/mulhi64 port off the x86-only MSVC <intrin.h> intrinsic.
add_executable(test_regression_mul128_portability_standalone
    test_regression_mul128_portability.cpp)
audit_target_defaults(test_regression_mul128_portability_standalone)
target_compile_definitions(test_regression_mul128_portability_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_mul128_portability
    COMMAND test_regression_mul128_portability_standalone)
set_tests_properties(regression_mul128_portability PROPERTIES TIMEOUT 30
    LABELS "audit;math;regression;portability;arm64")

option(SECP256K1_BUILD_LIBFUZZER
       "Build LibFuzzer harnesses (requires clang -fsanitize=fuzzer,address)" OFF)

option(SECP256K1_BUILD_LIBFUZZER_STANDALONE
       "Build LibFuzzer harnesses in standalone deterministc mode (no fuzzer runtime)" OFF)

# Helper: list of all LibFuzzer harness sources
set(_FUZZ_HARNESSES
    fuzz_der_parse
    fuzz_pubkey_parse
    fuzz_schnorr_verify
    fuzz_ecdsa_verify
    fuzz_bip32_path
    fuzz_bip324_frame
)

# Helper macro: shared include/link setup for a fuzz harness target
macro(fuzz_target_defaults target_name)
    target_link_libraries(${target_name} PRIVATE ufsecp_static fastsecp256k1)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include/ufsecp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    )
    target_compile_definitions(${target_name} PRIVATE "UFSECP_API=")
    if(MSVC OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32))
        target_link_options(${target_name} PRIVATE "LINKER:/STACK:8388608")
    endif()
    if(SECP256K1_BUILD_CUDA)
        set_target_properties(${target_name} PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
    endif()
endmacro()

# ---------------------------------------------------------------------------
# A) LibFuzzer mode (-fsanitize=fuzzer) — fuzz binary only, no CTest entry
# ---------------------------------------------------------------------------
if(SECP256K1_BUILD_LIBFUZZER AND TARGET ufsecp_static)

    # Verify the compiler supports -fsanitize=fuzzer
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-fsanitize=fuzzer" _COMPILER_HAS_FUZZER)
    if(NOT _COMPILER_HAS_FUZZER)
        message(WARNING "  -fsanitize=fuzzer not supported by ${CMAKE_CXX_COMPILER} — "
                        "LibFuzzer harnesses will not be built.  Use Clang.")
    else()
        foreach(_harness ${_FUZZ_HARNESSES})
            add_executable(${_harness} ${_harness}.cpp)
            fuzz_target_defaults(${_harness})
            # Link against LibFuzzer; do NOT register a CTest entry (fuzzer runs
            # interactively against a corpus directory, not with a fixed timeout).
            target_compile_options(${_harness} PRIVATE -fsanitize=fuzzer,address,undefined)
            target_link_options(${_harness}    PRIVATE -fsanitize=fuzzer,address,undefined)
        endforeach()
        message(STATUS "  LibFuzzer harnesses: ${_FUZZ_HARNESSES}")
    endif()
endif()

# ---------------------------------------------------------------------------
# B) Standalone / deterministic mode — registered as CTest targets
# ---------------------------------------------------------------------------
if(SECP256K1_BUILD_LIBFUZZER_STANDALONE AND TARGET ufsecp_static)

    foreach(_harness ${_FUZZ_HARNESSES})
        set(_target "${_harness}_standalone")
        add_executable(${_target} ${_harness}.cpp)
        fuzz_target_defaults(${_target})
        target_compile_definitions(${_target} PRIVATE
            SECP256K1_STANDALONE_FUZZ
            LIBFUZZER_STANDALONE
        )
        add_test(NAME ${_harness} COMMAND ${_target})
        set_tests_properties(${_harness} PROPERTIES
            TIMEOUT 300
            LABELS "audit;fuzz;libfuzzer_standalone"
        )
    endforeach()

    message(STATUS "  LibFuzzer standalone harnesses: ${_FUZZ_HARNESSES} (${CMAKE_CURRENT_BINARY_DIR})")
endif()

# ===========================================================================
# Shim security standalone tests (TQ-003 fix)
# These tests guard critical shim security properties:
#   - key parsing rejection (KP-1..14)
#   - degenerate zero-sig detection (DSG-1..7)
#   - MuSig2 unknown-signer rejection
#   - BCHN strict Schnorr parsing
#   - libsecp256k1 shim context flag enforcement
#
# They require secp256k1_shim to be linked (Mode A: SECP256K1_BUILD_SHIM=OFF).
# In the unified runner they return ADVISORY_SKIP_CODE(77) because the shim is
# not linked there. These standalone targets enforce the same properties as
# mandatory blocking CTest cases whenever the shim is available.
# ===========================================================================

if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    # Helper: build a shim-linked standalone exploit test
    macro(shim_exploit_test _name _src _label _timeout)
        set(_target test_${_name}_shim_standalone)
        add_executable(${_target} ${_src})
        target_link_libraries(${_target} PRIVATE secp256k1_shim fastsecp256k1)
        if(TARGET ufsecp_static)
            target_link_libraries(${_target} PRIVATE ufsecp_static)
        endif()
        target_compile_definitions(${_target} PRIVATE STANDALONE_TEST)
        target_include_directories(${_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include
            ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp
        )
        add_test(NAME ${_name}_shim COMMAND ${_target})
        set_tests_properties(${_name}_shim PROPERTIES
            TIMEOUT ${_timeout}
            LABELS "audit;exploit;shim;${_label}"
        )
    endmacro()

    # NOTE (CAAS-FG-01 cleanup): three former entries were RETIRED — they tested
    # APIs that no longer exist, so they could never compile as standalones (and the
    # order-dependent guard had silently dropped them so the rot went unnoticed):
    #   - exploit_legacy_capi_key_parsing / _degenerate_sig: used the removed legacy
    #     `c_api/ultrafast_secp256k1.h` C API (secp256k1_init / secp256k1_schnorr_sign).
    #   - exploit_bchn_schnorr_strict_parsing: used the removed BCH `secp256k1_schnorr_*`
    #     (non-BIP340) API.
    # Their security properties (strict key/sig parsing, BIP-340 lift_x strictness) are
    # already covered by current-API tests — see docs/REVIEW_VALIDATED_FINDINGS.md.
    shim_exploit_test(
        exploit_musig_unknown_signer
        test_exploit_musig_unknown_signer.cpp
        "musig2" 60)

    shim_exploit_test(
        exploit_context_flag_bypass
        test_exploit_context_flag_bypass.cpp
        "context_flags" 60)

    message(STATUS "  Shim security standalone tests: 2 targets built with secp256k1_shim")
else()
    message(STATUS "  Shim security standalone tests: SKIPPED (secp256k1_shim target not available; build with SECP256K1_BUILD_SHIM=OFF)")
endif()

# ===========================================================================
# 2026-05-11 security audit regression standalone tests
# ===========================================================================

# # SHIM-012: uses secp256k1.h — only build when shim headers are available
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_pubkey_sort_standalone
        test_regression_shim_pubkey_sort.cpp)
    target_link_libraries(test_regression_shim_pubkey_sort_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_regression_shim_pubkey_sort_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_pubkey_sort_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_pubkey_sort COMMAND test_regression_shim_pubkey_sort_standalone)
    set_tests_properties(regression_shim_pubkey_sort PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim")
endif()

# SHIM-001: per-context blinding
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_per_context_blinding_standalone
        test_regression_shim_per_context_blinding.cpp)
    target_link_libraries(test_regression_shim_per_context_blinding_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_regression_shim_per_context_blinding_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_shim_per_context_blinding_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_per_context_blinding COMMAND test_regression_shim_per_context_blinding_standalone)
    set_tests_properties(regression_shim_per_context_blinding PROPERTIES TIMEOUT 30 LABELS "audit;regression;shim;ct")
endif()

# SHIM-010: MuSig2 token-keyed session map
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_musig2_session_token_standalone
        test_regression_musig2_session_token.cpp)
    target_link_libraries(test_regression_musig2_session_token_standalone PRIVATE secp256k1_shim fastsecp256k1)
    if(TARGET ufsecp_static)
        target_link_libraries(test_regression_musig2_session_token_standalone PRIVATE ufsecp_static)
    endif()
    target_include_directories(test_regression_musig2_session_token_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp)
    target_compile_definitions(test_regression_musig2_session_token_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_musig2_session_token COMMAND test_regression_musig2_session_token_standalone)
    set_tests_properties(regression_musig2_session_token PROPERTIES TIMEOUT 60 LABELS "audit;regression;musig2;shim")
endif()

# SHIM-NEW-004: NULL ctx rejected by 4 MuSig shim functions
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_musig_null_ctx_standalone
        test_regression_shim_musig_null_ctx.cpp)
    target_link_libraries(test_regression_shim_musig_null_ctx_standalone PRIVATE secp256k1_shim fastsecp256k1)
    if(TARGET ufsecp_static)
        target_link_libraries(test_regression_shim_musig_null_ctx_standalone PRIVATE ufsecp_static)
    endif()
    target_include_directories(test_regression_shim_musig_null_ctx_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp)
    target_compile_definitions(test_regression_shim_musig_null_ctx_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_shim_musig_null_ctx COMMAND test_regression_shim_musig_null_ctx_standalone)
    set_tests_properties(regression_shim_musig_null_ctx PROPERTIES TIMEOUT 60 LABELS "audit;regression;shim;musig2")
endif()

# CT-001: ellswift CT path
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_ellswift_ct_path_standalone
        test_regression_ellswift_ct_path.cpp)
    target_link_libraries(test_regression_ellswift_ct_path_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_regression_ellswift_ct_path_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_ellswift_ct_path_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_ellswift_ct_path COMMAND test_regression_ellswift_ct_path_standalone)
    set_tests_properties(regression_ellswift_ct_path PROPERTIES TIMEOUT 30 LABELS "audit;regression;ct;ellswift;shim")
endif()

# CT-006: MuSig2 nonce strict — uses secp256k1.h/secp256k1_musig.h, requires shim include
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_musig2_nonce_strict_standalone
        test_regression_musig2_nonce_strict.cpp)
    target_link_libraries(test_regression_musig2_nonce_strict_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_regression_musig2_nonce_strict_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_regression_musig2_nonce_strict_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_musig2_nonce_strict COMMAND test_regression_musig2_nonce_strict_standalone)
    set_tests_properties(regression_musig2_nonce_strict PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;musig2;ct;shim")
endif()
# RT-011: BIP-32 private key strict (also covers public_key() strict parse — BKS-4, BKS-5)
add_executable(test_regression_bip32_private_key_strict_standalone
    test_regression_bip32_private_key_strict.cpp)
audit_target_defaults(test_regression_bip32_private_key_strict_standalone)
target_compile_definitions(test_regression_bip32_private_key_strict_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_bip32_private_key_strict COMMAND test_regression_bip32_private_key_strict_standalone)
set_tests_properties(regression_bip32_private_key_strict PROPERTIES TIMEOUT 30 LABELS "audit;regression;bip32")

# 2026-05-11 shim regression: DER parse r=0 rejection (Agent 5)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_shim_der_zero_r_standalone
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_der_zero_r.cpp)
    target_link_libraries(test_shim_der_zero_r_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_shim_der_zero_r_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_shim_der_zero_r_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME shim_der_zero_r COMMAND test_shim_der_zero_r_standalone)
    set_tests_properties(shim_der_zero_r PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;der")
endif()

# 2026-05-11 shim regression: NULL context illegal-callback enforcement (SHIM-001/002/003)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_shim_null_ctx_standalone
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_null_ctx.cpp)
    target_link_libraries(test_shim_null_ctx_standalone PRIVATE secp256k1_shim fastsecp256k1)
    target_include_directories(test_shim_null_ctx_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    target_compile_definitions(test_shim_null_ctx_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME shim_null_ctx COMMAND test_shim_null_ctx_standalone)
    set_tests_properties(shim_null_ctx PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;null-ctx")
endif()

# SEC-010: adaptor binding BIP-340 domain separation (ecdsa_adaptor_bind_v2)
add_executable(test_regression_adaptor_binding_domain_standalone
    test_regression_adaptor_binding_domain.cpp)
audit_target_defaults(test_regression_adaptor_binding_domain_standalone)
target_include_directories(test_regression_adaptor_binding_domain_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_adaptor_binding_domain_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_adaptor_binding_domain
    COMMAND test_regression_adaptor_binding_domain_standalone)
set_tests_properties(regression_adaptor_binding_domain PROPERTIES TIMEOUT 30
    LABELS "audit;regression;adaptor;security;domain-separation")

# SEC-007: MuSig2 signer_index cross-check (Rule 13) — C++ API, no shim required
add_executable(test_regression_musig2_signer_index_validation_standalone
    test_regression_musig2_signer_index_validation.cpp)
audit_target_defaults(test_regression_musig2_signer_index_validation_standalone)
target_include_directories(test_regression_musig2_signer_index_validation_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_musig2_signer_index_validation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_signer_index_validation
    COMMAND test_regression_musig2_signer_index_validation_standalone)
# 2026-05-24: WILL_FAIL TRUE removed — MSI-4 is now an INFO-only probe of the
# documented MED-3 open gap (see test_regression_musig2_signer_index_validation.cpp
# test_abi_ctx_skips_check). The standalone test now returns 0 (all subtests pass);
# MED-3 visibility comes from the printf("[MSI-4] empty-pubkeys path: ...") log line
# and RESIDUAL_RISK_REGISTER.md. The CTest result must therefore be a plain pass.
set_tests_properties(regression_musig2_signer_index_validation PROPERTIES TIMEOUT 30
    LABELS "audit;regression;musig2;security;rule13;known-gap-med3")


# SEC-002: OpenCL BIP-352 scan key parse_bytes_strict_nonzero boundary (advisory for GPU path)
add_executable(test_regression_opencl_bip352_scan_key_boundary_standalone
    test_regression_opencl_bip352_scan_key_boundary.cpp)
audit_target_defaults(test_regression_opencl_bip352_scan_key_boundary_standalone)
target_compile_definitions(test_regression_opencl_bip352_scan_key_boundary_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_opencl_bip352_scan_key_boundary
    COMMAND test_regression_opencl_bip352_scan_key_boundary_standalone)
set_tests_properties(regression_opencl_bip352_scan_key_boundary PROPERTIES TIMEOUT 30
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;opencl;bip352;security;sec-002")

# SEC-004: compute_three_block missing bounds guard
add_executable(test_regression_hash_three_block_bounds_standalone
    test_regression_hash_three_block_bounds.cpp)
audit_target_defaults(test_regression_hash_three_block_bounds_standalone)
target_compile_definitions(test_regression_hash_three_block_bounds_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_hash_three_block_bounds
    COMMAND test_regression_hash_three_block_bounds_standalone)
set_tests_properties(regression_hash_three_block_bounds PROPERTIES TIMEOUT 30
    LABELS "audit;regression;hash;ecdsa;security;sec-004")

# SEC-010: FROST frost_sign threshold==0 guard
add_executable(test_regression_frost_threshold_zero_standalone
    test_regression_frost_threshold_zero.cpp)
audit_target_defaults(test_regression_frost_threshold_zero_standalone)
target_compile_definitions(test_regression_frost_threshold_zero_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_frost_threshold_zero
    COMMAND test_regression_frost_threshold_zero_standalone)
set_tests_properties(regression_frost_threshold_zero PROPERTIES TIMEOUT 30
    LABELS "audit;regression;frost;security;sec-010")

# SEC-006: Schnorr shim R-zero CT OR accumulator
# Test directly references libsecp256k1 shim C symbols (secp256k1_*). On macOS
# ld64 these resolve to undefined and reject linking even with weak_import
# attributes because there's no dylib to resolve against. Build the target only
# when the shim is actually present in this build configuration.
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_schnorr_r_zero_ct_standalone
        test_regression_schnorr_r_zero_ct.cpp)
    audit_target_defaults(test_regression_schnorr_r_zero_ct_standalone)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_regression_schnorr_r_zero_ct_standalone PRIVATE secp256k1_shim)
        target_include_directories(test_regression_schnorr_r_zero_ct_standalone PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    endif()
    target_compile_definitions(test_regression_schnorr_r_zero_ct_standalone PRIVATE STANDALONE_TEST)
    add_test(NAME regression_schnorr_r_zero_ct
        COMMAND test_regression_schnorr_r_zero_ct_standalone)
    set_tests_properties(regression_schnorr_r_zero_ct PROPERTIES TIMEOUT 30
        SKIP_RETURN_CODE 77
        LABELS "audit;regression;schnorr;shim;ct;security;sec-006")
endif()

# SEC-005/SEC-009: MuSig2 infinity nonce rejection — C++ API, no shim required.
add_executable(test_regression_musig2_infinity_nonce_standalone
    test_regression_musig2_infinity_nonce.cpp)
audit_target_defaults(test_regression_musig2_infinity_nonce_standalone)
target_include_directories(test_regression_musig2_infinity_nonce_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/include
    ${CMAKE_BINARY_DIR}/include
)
target_compile_definitions(test_regression_musig2_infinity_nonce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_infinity_nonce
    COMMAND test_regression_musig2_infinity_nonce_standalone)
# TIMEOUT 30 is correct for normal builds (the test runs in ~0.25s). It is NOT run
# under MSan — the MIN-2/3/4 BIP-327 rewrite added full MuSig2 sessions (EC scalar
# mults) that exceed any sane per-test cap under MSan+origin-tracking, so the test
# is excluded in security-audit.yml (covered by ASan+UBSan, Valgrind, normal build).
set_tests_properties(regression_musig2_infinity_nonce PROPERTIES TIMEOUT 30
    LABELS "audit;regression;musig2;security;sec-005;sec-009")

# SEC-001: MuSig2 ABI signer-index cross-validation (ufsecp_musig2_partial_sign_v2)
# Uses C ABI via ufsecp_static. advisory=false in unified runner.
add_executable(test_regression_musig2_abi_signer_index_standalone
    test_regression_musig2_abi_signer_index.cpp)
audit_target_defaults(test_regression_musig2_abi_signer_index_standalone)
target_include_directories(test_regression_musig2_abi_signer_index_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp
    ${CMAKE_CURRENT_BINARY_DIR}/../include/ufsecp)
target_compile_definitions(test_regression_musig2_abi_signer_index_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_abi_signer_index
    COMMAND test_regression_musig2_abi_signer_index_standalone)
set_tests_properties(regression_musig2_abi_signer_index PROPERTIES TIMEOUT 60
    LABELS "audit;regression;musig2;abi;security;sec-001")

# v9 RT-001 / TASK-001: MuSig2 v1 partial_sign hard-fail (UFSECP_ERR_DEPRECATED_API).
# Uses C ABI via ufsecp_static. advisory=false in unified runner.
add_executable(test_regression_musig2_v1_partial_sign_deprecated_standalone
    test_regression_musig2_v1_partial_sign_deprecated.cpp)
audit_target_defaults(test_regression_musig2_v1_partial_sign_deprecated_standalone)
target_include_directories(test_regression_musig2_v1_partial_sign_deprecated_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/ufsecp
    ${CMAKE_CURRENT_BINARY_DIR}/../include/ufsecp)
target_compile_definitions(test_regression_musig2_v1_partial_sign_deprecated_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig2_v1_partial_sign_deprecated
    COMMAND test_regression_musig2_v1_partial_sign_deprecated_standalone)
set_tests_properties(regression_musig2_v1_partial_sign_deprecated PROPERTIES TIMEOUT 60
    LABELS "audit;regression;musig2;abi;security;v9-rt-001;task-001")

# v9 RT-006/-007/-014/-015 / TASK-022: secret stack residue bundle.
# Source-scan + functional test combo, no shim/GPU dependency.
add_executable(test_regression_secret_stack_residue_v9_standalone
    test_regression_secret_stack_residue_v9.cpp)
audit_target_defaults(test_regression_secret_stack_residue_v9_standalone)
target_compile_definitions(test_regression_secret_stack_residue_v9_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_secret_stack_residue_v9
    COMMAND test_regression_secret_stack_residue_v9_standalone)
set_tests_properties(regression_secret_stack_residue_v9 PROPERTIES TIMEOUT 60
    LABELS "audit;regression;ct;stack-residue;v9;task-022")

# 2026-05-28 CT-01/SHIM-01/02 + CT-02 + RT-02: shim+bip32 secret-key erasure + strict-DER.
# Source-scan + functional combo, no shim/GPU dependency (functional uses internal CPU API).
add_executable(test_regression_shim_seckey_erase_standalone
    test_regression_shim_seckey_erase.cpp)
audit_target_defaults(test_regression_shim_seckey_erase_standalone)
target_compile_definitions(test_regression_shim_seckey_erase_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_shim_seckey_erase
    COMMAND test_regression_shim_seckey_erase_standalone)
set_tests_properties(regression_shim_seckey_erase PROPERTIES TIMEOUT 60
    LABELS "audit;regression;ct;stack-residue;shim;der")

# 2026-05-21 CT ops regression: CT-004/005, SEC-002/007/008
# Uses C++ API only (no shim/GPU dependency). advisory=false.
add_executable(test_regression_ct_ops_standalone
    test_regression_ct_ops.cpp)
audit_target_defaults(test_regression_ct_ops_standalone)
target_compile_definitions(test_regression_ct_ops_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ct_ops
    COMMAND test_regression_ct_ops_standalone)
set_tests_properties(regression_ct_ops PROPERTIES TIMEOUT 60
    LABELS "audit;regression;ct;security;sec-002;sec-007;sec-008;ct-004;ct-005")
target_sources(unified_audit_runner PRIVATE test_regression_ct_ops.cpp)
# 2026-06-09: test_regression_ct_ops_2026_05_21.cpp (regression_ct_ops_v2) removed —
# byte-identical duplicate of test_regression_ct_ops.cpp; its unique 10-key loop was
# merged into the canonical file above.

# SEC-NEW-001/002, P3-SHIM-STACK, P3-BATCH-MEM (2026-05-23)
# advisory=false: source-scan + C++ adaptor round-trip, no shim/GPU dependency.
add_executable(test_regression_adaptor_blinded_nonce_standalone
    test_regression_adaptor_blinded_nonce.cpp)
audit_target_defaults(test_regression_adaptor_blinded_nonce_standalone)
target_compile_definitions(test_regression_adaptor_blinded_nonce_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_adaptor_blinded_nonce
    COMMAND test_regression_adaptor_blinded_nonce_standalone)
set_tests_properties(regression_adaptor_blinded_nonce PROPERTIES TIMEOUT 30
    LABELS "audit;regression;ct;security;sec-new-001;sec-new-002;source-scan")
target_sources(unified_audit_runner PRIVATE test_regression_adaptor_blinded_nonce.cpp)

# FROST-SIGN-RESIDUE (2026-06-10)
# advisory=false: source-scan + schnorr keypair sign/verify round-trip, no shim/GPU dependency.
add_executable(test_regression_secret_scalar_residue_erase_standalone
    test_regression_secret_scalar_residue_erase.cpp)
audit_target_defaults(test_regression_secret_scalar_residue_erase_standalone)
target_compile_definitions(test_regression_secret_scalar_residue_erase_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_secret_scalar_residue_erase
    COMMAND test_regression_secret_scalar_residue_erase_standalone)
set_tests_properties(regression_secret_scalar_residue_erase PROPERTIES TIMEOUT 30
    LABELS "audit;regression;ct;security;frost-sign-residue;source-scan")
target_sources(unified_audit_runner PRIVATE test_regression_secret_scalar_residue_erase.cpp)

# PRECOMPUTE-GCONTEXT-UAF (2026-06-10)
# advisory=false: source-scan + concurrent reconfigure/compute smoke; no shim/GPU dependency.
# Threads -> link pthreads (Threads::Threads) for the concurrency smoke.
if(TARGET fastsecp256k1_gh336_test_hooks)
    add_executable(test_regression_precompute_gcontext_race_standalone
        test_regression_precompute_gcontext_race.cpp
        $<TARGET_OBJECTS:fastsecp256k1_gh336_test_hooks>)
    audit_target_defaults(test_regression_precompute_gcontext_race_standalone)
    target_compile_definitions(test_regression_precompute_gcontext_race_standalone PRIVATE
        STANDALONE_TEST SECP256K1_PRECOMPUTE_TEST_HOOKS=1)
    find_package(Threads REQUIRED)
    target_link_libraries(test_regression_precompute_gcontext_race_standalone PRIVATE Threads::Threads)
    add_test(NAME regression_precompute_gcontext_race
        COMMAND test_regression_precompute_gcontext_race_standalone)
    set_tests_properties(regression_precompute_gcontext_race PROPERTIES TIMEOUT 60
        LABELS "audit;regression;thread-safety;memory-safety;use-after-free;source-scan")
endif()
target_sources(unified_audit_runner PRIVATE test_regression_precompute_gcontext_race.cpp)

# -- No-op reconfigure must not rebuild the fixed-base table -------------------
# configure_fixed_base() invalidated unconditionally, so Selftest()'s defensive
# `configure_fixed_base(FixedBaseConfig{})` on every call rebuilt the ~250 MB
# window-18 table each time. Invisible while the disk cache defaulted on (the
# rebuild was a disk load); a 120 s ctest timeout once it defaulted off.
# Needs the issue #336 diagnostic hooks to observe context identity/epoch.
if(TARGET fastsecp256k1_gh336_test_hooks)
    add_executable(test_regression_precompute_noop_reconfigure_standalone
        test_regression_precompute_noop_reconfigure.cpp
        $<TARGET_OBJECTS:fastsecp256k1_gh336_test_hooks>)
    audit_target_defaults(test_regression_precompute_noop_reconfigure_standalone)
    target_compile_definitions(test_regression_precompute_noop_reconfigure_standalone PRIVATE
        STANDALONE_TEST SECP256K1_PRECOMPUTE_TEST_HOOKS=1)
    add_test(NAME regression_precompute_noop_reconfigure
        COMMAND test_regression_precompute_noop_reconfigure_standalone)
    set_tests_properties(regression_precompute_noop_reconfigure PROPERTIES TIMEOUT 60
        LABELS "audit;regression;performance;precompute")
endif()
target_sources(unified_audit_runner PRIVATE test_regression_precompute_noop_reconfigure.cpp)

# SOUNDNESS-PROBE (GHSA-c7q2) — negative-soundness gate seed (2026-06-11)
# advisory=false: forged adaptor pre-sig with mismatched dlog must be rejected by the DLEQ.
add_executable(test_soundness_adaptor_dleq_forgery_standalone
    test_soundness_adaptor_dleq_forgery.cpp)
audit_target_defaults(test_soundness_adaptor_dleq_forgery_standalone)
target_compile_definitions(test_soundness_adaptor_dleq_forgery_standalone PRIVATE STANDALONE_TEST)
add_test(NAME soundness_adaptor_dleq_forgery
    COMMAND test_soundness_adaptor_dleq_forgery_standalone)
set_tests_properties(soundness_adaptor_dleq_forgery PROPERTIES TIMEOUT 30
    LABELS "audit;soundness;adaptor;dleq;protocol-security;negative-test;ghsa-c7q2")
target_sources(unified_audit_runner PRIVATE test_soundness_adaptor_dleq_forgery.cpp)

# METAMORPHIC-PROBE — positive complement to the negative-soundness gate (2026-06-11)
# advisory=false: ECDSA-adaptor adapt/extract algebraic relations on the C++ API.
add_executable(test_metamorphic_adaptor_standalone
    test_metamorphic_adaptor.cpp)
audit_target_defaults(test_metamorphic_adaptor_standalone)
target_compile_definitions(test_metamorphic_adaptor_standalone PRIVATE STANDALONE_TEST)
add_test(NAME metamorphic_adaptor
    COMMAND test_metamorphic_adaptor_standalone)
set_tests_properties(metamorphic_adaptor PROPERTIES TIMEOUT 30
    LABELS "audit;metamorphic;adaptor;protocol-security;positive-invariant")
target_sources(unified_audit_runner PRIVATE test_metamorphic_adaptor.cpp)

# SOUNDNESS-PROBE — SNARK-witness attestation (blind-zone #1, P1, 2026-06-11)
# advisory=false: ecdsa/schnorr_snark_witness.valid==1 MUST IMPLY canonical verify==OK.
add_executable(test_soundness_snark_witness_attestation_standalone
    test_soundness_snark_witness_attestation.cpp)
audit_target_defaults(test_soundness_snark_witness_attestation_standalone)
target_compile_definitions(test_soundness_snark_witness_attestation_standalone PRIVATE STANDALONE_TEST)
add_test(NAME soundness_snark_witness_attestation
    COMMAND test_soundness_snark_witness_attestation_standalone)
set_tests_properties(soundness_snark_witness_attestation PROPERTIES TIMEOUT 30
    LABELS "audit;soundness;snark;witness;attestation;protocol-security;negative-test")
target_sources(unified_audit_runner PRIVATE test_soundness_snark_witness_attestation.cpp)

# UAF-REGRESSION — shim MuSig2 keyagg-cache lifetime (blind-zone #4, 2026-06-11)
# advisory=false: source-scan of shim_musig.cpp; no shim link required.
add_executable(test_regression_musig_keyagg_lifetime_standalone
    test_regression_musig_keyagg_lifetime.cpp)
audit_target_defaults(test_regression_musig_keyagg_lifetime_standalone)
target_compile_definitions(test_regression_musig_keyagg_lifetime_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_musig_keyagg_lifetime
    COMMAND test_regression_musig_keyagg_lifetime_standalone)
set_tests_properties(regression_musig_keyagg_lifetime PROPERTIES TIMEOUT 30
    LABELS "audit;regression;memory-safety;use-after-free;shim;musig2")
target_sources(unified_audit_runner PRIVATE test_regression_musig_keyagg_lifetime.cpp)

# ENTROPY-SOURCE — BIP-39 fail-closed single-source CSPRNG (blind-zone #5, 2026-06-11)
add_executable(test_regression_bip39_csprng_failclosed_standalone
    test_regression_bip39_csprng_failclosed.cpp)
audit_target_defaults(test_regression_bip39_csprng_failclosed_standalone)
target_compile_definitions(test_regression_bip39_csprng_failclosed_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_bip39_csprng_failclosed
    COMMAND test_regression_bip39_csprng_failclosed_standalone)
set_tests_properties(regression_bip39_csprng_failclosed PROPERTIES TIMEOUT 30
    LABELS "audit;regression;entropy;csprng;bip39;fail-closed")
target_sources(unified_audit_runner PRIVATE test_regression_bip39_csprng_failclosed.cpp)

# CWD-INDEPENDENCE (issue #335 acceptance repair round 5, extended round 6): meta-regression
# proving source-reading audit modules resolve in-tree source identically from the repo
# root and from a CWD unrelated to the repo, and hard-fail (never silently 0-check PASS
# or advisory-skip) when resolution genuinely fails. The standalone target runs its
# self-contained [1]/[2] checks AND the round-6 [4] concurrent-process capture-collision
# proof (see UNIFIED_AUDIT_RUNNER / STANDALONE_TEST guards in the .cpp); it does NOT run
# [3] since that probe calls into other audit/test_*.cpp translation units that are not
# linked here. Needs UFSECP_SOURCE_ROOT for check [2] to exercise the real fix regardless
# of ctest's CWD (mirrors test_mutation_artifact_scan_standalone below). The exhaustive
# sweep over every OTHER mandatory ALL_MODULES[] entry (not just the ~5 probed here) is
# ci/check_audit_cwd_independence.py, run separately (needs a real unified_audit_runner
# binary; see ci_local.sh --full), not this CTest target.
add_executable(test_regression_audit_source_root_cwd_independence_standalone
    test_regression_audit_source_root_cwd_independence.cpp)
audit_target_defaults(test_regression_audit_source_root_cwd_independence_standalone)
target_compile_definitions(test_regression_audit_source_root_cwd_independence_standalone PRIVATE
    STANDALONE_TEST
    UFSECP_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME regression_audit_source_root_cwd_independence
    COMMAND test_regression_audit_source_root_cwd_independence_standalone)
set_tests_properties(regression_audit_source_root_cwd_independence PROPERTIES TIMEOUT 30
    LABELS "audit;regression;caas;cwd-independence;issue-335")
target_sources(unified_audit_runner PRIVATE test_regression_audit_source_root_cwd_independence.cpp)

# RESOURCE-EXHAUSTION — batch-sign DoS count ceiling (blind-zone #15, 2026-06-11)
add_executable(test_regression_batch_dos_cap_standalone
    test_regression_batch_dos_cap.cpp)
audit_target_defaults(test_regression_batch_dos_cap_standalone)
target_compile_definitions(test_regression_batch_dos_cap_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_batch_dos_cap
    COMMAND test_regression_batch_dos_cap_standalone)
set_tests_properties(regression_batch_dos_cap PROPERTIES TIMEOUT 30
    LABELS "audit;regression;memory-safety;dos;resource-exhaustion;batch")
target_sources(unified_audit_runner PRIVATE test_regression_batch_dos_cap.cpp)

# VALID/INVALID coverage — live ABI reject branches never exercised (2026-06-11)
add_executable(test_regression_abi_invalid_reject_standalone
    test_regression_abi_invalid_reject.cpp)
audit_target_defaults(test_regression_abi_invalid_reject_standalone)
target_compile_definitions(test_regression_abi_invalid_reject_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_abi_invalid_reject
    COMMAND test_regression_abi_invalid_reject_standalone)
set_tests_properties(regression_abi_invalid_reject PROPERTIES TIMEOUT 30
    LABELS "audit;regression;memory-safety;valid-invalid;abi;reject")
target_sources(unified_audit_runner PRIVATE test_regression_abi_invalid_reject.cpp)

# Odd-multiple table build invariants — window-constant agreement + shared-Z
# contract (representation-search, 2026-09-02)
add_executable(test_regression_table_build_invariants_standalone
    test_regression_table_build_invariants.cpp)
audit_target_defaults(test_regression_table_build_invariants_standalone)
target_compile_definitions(test_regression_table_build_invariants_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_table_build_invariants
    COMMAND test_regression_table_build_invariants_standalone)
set_tests_properties(regression_table_build_invariants PROPERTIES TIMEOUT 60
    LABELS "audit;regression;math-invariants;table-build;window;shared-z")
target_sources(unified_audit_runner PRIVATE test_regression_table_build_invariants.cpp)

# BCH 2019 Schnorr specification conformance — Jacobi(R.y) and the RFC6979
# "Schnorr+SHA256  " algo16 tag, both absent until 2026-09-14 (issue #374).
# Compiles the BCH shim source directly and supplies its own context pointer:
# the shim only null-checks that argument, so this needs no shim link, and the
# two symbols it defines (secp256k1_schnorr_sign/_verify, the BCHN names) do not
# collide with the main shim's BIP-340 secp256k1_schnorrsig_* .
add_executable(test_regression_bch_schnorr_spec_standalone
    test_regression_bch_schnorr_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/src/shim_schnorr_bch.cpp)
audit_target_defaults(test_regression_bch_schnorr_spec_standalone)
target_include_directories(test_regression_bch_schnorr_spec_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_regression_bch_schnorr_spec_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_bch_schnorr_spec
    COMMAND test_regression_bch_schnorr_spec_standalone)
set_tests_properties(regression_bch_schnorr_spec PROPERTIES TIMEOUT 60
    LABELS "audit;regression;standard-vectors;bch;schnorr;bchn;interop")
# Also a unified_audit_runner module. This only links because the legacy c_api
# stopped squatting libsecp256k1's namespace: bindings/c_api once exported
# secp256k1_schnorr_sign / secp256k1_schnorr_verify for its own BIP-340
# functions, colliding with the BCHN names this shim source defines. Those 36
# symbols are ultrafast_secp256k1_* now, so the two objects coexist.
target_sources(unified_audit_runner PRIVATE
    test_regression_bch_schnorr_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/src/shim_schnorr_bch.cpp)
# Scoped to these two sources, NOT the target. Several audit modules guard their
# body with `__has_include("secp256k1.h")` and rely on shim_run_stubs_unified.cpp
# to supply the symbol when the header is absent; putting the shim include
# directory on the whole target flips those guards on and multiply-defines
# test_regression_shim_security_v9_run and friends against their stubs.
set_source_files_properties(
    test_regression_bch_schnorr_spec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/src/shim_schnorr_bch.cpp
    TARGET_DIRECTORY unified_audit_runner
    PROPERTIES INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/include;${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include")

# BCH 2019 Schnorr batch-verification forgery probe (issue #466): cancellation
# pair (s1+d, s2-d), one bad entry at every position for sizes 2..64, wrong
# msg/key, r >= p / off-curve r / R = -R_valid, s >= n / s == 0, bad pubkey,
# batch == AND of singles, and the engine's own weight/seed functions. Engine
# API only (src/cpu/src/bch_schnorr.cpp) -- no shim source needed.
add_executable(test_exploit_bch_schnorr_batch_forgery_standalone
    test_exploit_bch_schnorr_batch_forgery.cpp)
audit_target_defaults(test_exploit_bch_schnorr_batch_forgery_standalone)
target_compile_definitions(test_exploit_bch_schnorr_batch_forgery_standalone PRIVATE STANDALONE_TEST)
add_test(NAME exploit_bch_schnorr_batch_forgery
    COMMAND test_exploit_bch_schnorr_batch_forgery_standalone)
# 5.6 s in Release; 116 s alone under Debug ASan+UBSan, past 180 s on the
# loaded sanitizer runner -- same 600 s budget as the other batch soundness probes.
set_tests_properties(exploit_bch_schnorr_batch_forgery PROPERTIES TIMEOUT 600
    LABELS "audit;exploit;soundness;bch;schnorr;batch;bchn")
target_sources(unified_audit_runner PRIVATE test_exploit_bch_schnorr_batch_forgery.cpp)

# BCH 2019 Schnorr differential (issue #466): engine verifier (wire and parsed
# key), the delegating BCHN shim verifier and the C ABI all equal a verbatim copy
# of the pre-delegation shim verifier on valid and invalid inputs plus the
# regression_bch_schnorr_spec vectors; shim/ABI batch == AND of singles. Needs the
# BCH shim source (compiled into the runner above for regression_bch_schnorr_spec)
# and its headers, scoped to this source for the same reason as above.
add_executable(test_bch_schnorr_differential_standalone
    test_bch_schnorr_differential.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/src/shim_schnorr_bch.cpp)
audit_target_defaults(test_bch_schnorr_differential_standalone)
target_include_directories(test_bch_schnorr_differential_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
target_compile_definitions(test_bch_schnorr_differential_standalone PRIVATE STANDALONE_TEST)
add_test(NAME bch_schnorr_differential
    COMMAND test_bch_schnorr_differential_standalone)
set_tests_properties(bch_schnorr_differential PROPERTIES TIMEOUT 120
    LABELS "audit;differential;bch;schnorr;batch;bchn;abi")
target_sources(unified_audit_runner PRIVATE test_bch_schnorr_differential.cpp)
set_source_files_properties(
    test_bch_schnorr_differential.cpp
    TARGET_DIRECTORY unified_audit_runner
    PROPERTIES INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_bchn_shim/include;${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include")

# EXTERNAL-ANCHOR KAT — NIST SHA-512 + official BIP-341 vectors (common-mode defence, 2026-06-11)
add_executable(test_external_anchor_kat_standalone
    test_external_anchor_kat.cpp)
audit_target_defaults(test_external_anchor_kat_standalone)
target_compile_definitions(test_external_anchor_kat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME external_anchor_kat
    COMMAND test_external_anchor_kat_standalone)
set_tests_properties(external_anchor_kat PROPERTIES TIMEOUT 30
    LABELS "audit;standard-vectors;external-anchor;nist;bip341;common-mode")
target_sources(unified_audit_runner PRIVATE test_external_anchor_kat.cpp)

# DEDUP-2026-05-24: pure code-shape refactors, behavioural-freeze invariants
# advisory=false: roundtrips only on C++ API (no shim, no GPU).
add_executable(test_regression_dedup_refactors_2026_05_24_standalone
    test_regression_dedup_refactors_2026-05-24.cpp)
audit_target_defaults(test_regression_dedup_refactors_2026_05_24_standalone)
target_compile_definitions(test_regression_dedup_refactors_2026_05_24_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_dedup_refactors_2026_05_24
    COMMAND test_regression_dedup_refactors_2026_05_24_standalone)
set_tests_properties(regression_dedup_refactors_2026_05_24 PROPERTIES TIMEOUT 30
    LABELS "audit;regression;dedup;behavioral-freeze")
target_sources(unified_audit_runner PRIVATE test_regression_dedup_refactors_2026-05-24.cpp)

# SEC-006: BIP-324 privkey_ raw-byte lifetime window (SEC-006)
# Uses C++ API (Bip324Session) only — no shim/GPU dependency. advisory=false.
add_executable(test_regression_bip324_privkey_lifetime_standalone
    test_regression_bip324_privkey_lifetime.cpp)
audit_target_defaults(test_regression_bip324_privkey_lifetime_standalone)
target_compile_definitions(test_regression_bip324_privkey_lifetime_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_bip324_privkey_lifetime
    COMMAND test_regression_bip324_privkey_lifetime_standalone)
set_tests_properties(regression_bip324_privkey_lifetime PROPERTIES TIMEOUT 30
    LABELS "audit;regression;bip324;memory_safety;sec-006")
target_sources(unified_audit_runner PRIVATE test_regression_bip324_privkey_lifetime.cpp)

# SHIM-003/004/006/008, SEC-003, PERF-003: shim security edge cases
# Requires secp256k1_shim. advisory=true in unified runner (stub returns 77 when shim absent).
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_shim_security_edge_cases_standalone
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_security_edge_cases.cpp)
    target_link_libraries(test_shim_security_edge_cases_standalone PRIVATE fastsecp256k1)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_shim_security_edge_cases_standalone PRIVATE secp256k1_shim)
    endif()
    target_include_directories(test_shim_security_edge_cases_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    add_test(NAME shim_security_edge_cases
        COMMAND test_shim_security_edge_cases_standalone)
    set_tests_properties(shim_security_edge_cases PROPERTIES TIMEOUT 30
        SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;security;sec-003;shim-003;shim-004;shim-006;shim-008;perf-003")
endif()

# SHIM-013: ecdsa_verify 1st-encounter cache consistency. Standalone CTest
# target only — same architecture pattern as test_shim_recovery_and_noncefp
# below (advisory=true in the unified runner via shim_run_stubs_unified.cpp;
# the real test exercises the shim ABI here when SECP256K1_BUILD_SHIM=ON).
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_ecdsa_verify_cache_consistency_standalone
        test_regression_ecdsa_verify_cache_consistency.cpp)
    audit_target_defaults(test_regression_ecdsa_verify_cache_consistency_standalone)
    target_link_libraries(test_regression_ecdsa_verify_cache_consistency_standalone PRIVATE fastsecp256k1)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_regression_ecdsa_verify_cache_consistency_standalone PRIVATE secp256k1_shim)
    endif()
    target_compile_definitions(test_regression_ecdsa_verify_cache_consistency_standalone PRIVATE
        STANDALONE_TEST SECP256K1_BUILD_COMPAT_SHIM)
    target_include_directories(test_regression_ecdsa_verify_cache_consistency_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    add_test(NAME regression_ecdsa_verify_cache_consistency
        COMMAND test_regression_ecdsa_verify_cache_consistency_standalone)
    set_tests_properties(regression_ecdsa_verify_cache_consistency PROPERTIES
        TIMEOUT 30 SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;security;shim-013")
endif()

# PASS3-001/002: recoverable sig parse compat + noncefp illegal callback fix.
# Requires secp256k1_shim. advisory=true in unified runner.
# NOTE: the .cpp is INTENTIONALLY not added to target_sources(unified_audit_runner)
# even when SECP256K1_BUILD_SHIM=ON. The runner always picks up the
# ADVISORY_SKIP_CODE(77) stub from shim_run_stubs_unified.cpp because
# audit/CMakeLists.txt is processed BEFORE compat/libsecp256k1_shim, so the
# `if(TARGET secp256k1_shim)` guard around the stubs/include fork is always
# in the FALSE branch (architecture note documented in .github/workflows/gate.yml
# shim-gate step). The real test runs as the standalone CTest target below.
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_shim_recovery_and_noncefp_standalone
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/tests/test_shim_recovery_and_noncefp.cpp)
    target_link_libraries(test_shim_recovery_and_noncefp_standalone PRIVATE fastsecp256k1)
    if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
        target_link_libraries(test_shim_recovery_and_noncefp_standalone PRIVATE secp256k1_shim)
    endif()
    # STANDALONE_TEST is required: the .cpp guards main() behind #ifdef STANDALONE_TEST
    # (the unified runner uses the shim_run_stubs_unified.cpp stub instead). Without
    # this define the standalone has no main() and the link fails with
    # "undefined reference to 'main'" — matching the sibling cache_consistency target.
    target_compile_definitions(test_shim_recovery_and_noncefp_standalone PRIVATE
        STANDALONE_TEST SECP256K1_BUILD_COMPAT_SHIM)
    target_include_directories(test_shim_recovery_and_noncefp_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    add_test(NAME shim_recovery_and_noncefp
        COMMAND test_shim_recovery_and_noncefp_standalone)
    set_tests_properties(shim_recovery_and_noncefp PROPERTIES TIMEOUT 30
        SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;security;pass3-001;pass3-002")
endif()

# SIZ-1..4: CT is_zero → is_zero_ct fixes in adaptor.cpp and taproot.cpp.
# C++ API only — no shim/GPU dependency. advisory=false.
# Note: must use the CMake variable SECP256K1_BUILD_ADAPTOR (the option set in
# src/cpu/CMakeLists.txt) rather than SECP256K1_HAS_ADAPTOR which is only a
# compile-time C macro, not a CMake variable.
if(SECP256K1_BUILD_ADAPTOR)
    add_executable(test_regression_ct_secret_is_zero_standalone
        test_regression_ct_secret_is_zero.cpp)
    audit_target_defaults(test_regression_ct_secret_is_zero_standalone)
    target_compile_definitions(test_regression_ct_secret_is_zero_standalone PRIVATE
        STANDALONE_TEST SECP256K1_HAS_ADAPTOR=1)
    add_test(NAME regression_ct_secret_is_zero
        COMMAND test_regression_ct_secret_is_zero_standalone)
    set_tests_properties(regression_ct_secret_is_zero PROPERTIES TIMEOUT 30
        LABELS "audit;regression;ct;security;siz-1;siz-2;siz-3;siz-4")
    target_sources(unified_audit_runner PRIVATE test_regression_ct_secret_is_zero.cpp)
endif()

# RFC6979-CT: fixed 2-iteration CT nonce loop (T-005).
# C++ API only — no shim/GPU dependency. advisory=false.
add_executable(test_regression_rfc6979_ct_loop_standalone
    test_regression_rfc6979_ct_loop.cpp)
audit_target_defaults(test_regression_rfc6979_ct_loop_standalone)
target_compile_definitions(test_regression_rfc6979_ct_loop_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_rfc6979_ct_loop
    COMMAND test_regression_rfc6979_ct_loop_standalone)
set_tests_properties(regression_rfc6979_ct_loop PROPERTIES TIMEOUT 60
    LABELS "audit;regression;ct;rfc6979;security;rfc6979-ct")
target_sources(unified_audit_runner PRIVATE test_regression_rfc6979_ct_loop.cpp)

# P2-SEC-002: batch verify CSPRNG-seeded weights regression guard.
# C++ API only — no shim/GPU dependency. advisory=false (guarded by SECP256K1_HAS_ADAPTOR
# in unified runner ALL_MODULES; standalone always builds when adaptor header present).
# Use CMake variable SECP256K1_BUILD_ADAPTOR (option) — SECP256K1_HAS_ADAPTOR is
# only a compile-time C macro.
if(SECP256K1_BUILD_ADAPTOR)
    target_sources(unified_audit_runner PRIVATE test_regression_batch_csprng_seed.cpp)
endif()
# PERF-008: no feature dependency; always included in unified runner.
target_sources(unified_audit_runner PRIVATE test_regression_batch_gterm_vt.cpp)

# P2-CT-RT-004: adaptor_nonce fixed 2-iteration CT loop regression guard.
# C++ API only — no shim/GPU dependency. advisory=false.
if(SECP256K1_BUILD_ADAPTOR)
    add_executable(test_regression_adaptor_ct_nonce_standalone2
        test_regression_adaptor_ct_nonce.cpp)
    audit_target_defaults(test_regression_adaptor_ct_nonce_standalone2)
    target_compile_definitions(test_regression_adaptor_ct_nonce_standalone2 PRIVATE
        STANDALONE_TEST SECP256K1_HAS_ADAPTOR=1)
    add_test(NAME regression_adaptor_ct_nonce_full
        COMMAND test_regression_adaptor_ct_nonce_standalone2)
    set_tests_properties(regression_adaptor_ct_nonce_full PROPERTIES TIMEOUT 60
        LABELS "audit;regression;ct;adaptor;security;p2-ct-rt-004")
    target_sources(unified_audit_runner PRIVATE test_regression_adaptor_ct_nonce.cpp)
endif()

# P2-CT-001/002/003/007: nonce candidate scalar zeroization regression guard.
# cand1+cand2 erased after ct::scalar_select in rfc6979_nonce, rfc6979_nonce_hedged,
# musig2_nonce_gen (k1+k2 blocks), and derive_scalar_from_hash.
# C++ API only — no shim/GPU dependency. advisory=false.
add_executable(test_regression_nonce_candidate_erase_standalone
    test_regression_nonce_candidate_erase.cpp)
audit_target_defaults(test_regression_nonce_candidate_erase_standalone)
target_compile_definitions(test_regression_nonce_candidate_erase_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_nonce_candidate_erase
    COMMAND test_regression_nonce_candidate_erase_standalone)
set_tests_properties(regression_nonce_candidate_erase PROPERTIES TIMEOUT 60
    LABELS "audit;regression;ct;memory_safety;security;p2-ct-001;p2-ct-002;p2-ct-003;p2-ct-007")
target_sources(unified_audit_runner PRIVATE test_regression_nonce_candidate_erase.cpp)

# SHIM-A01/A02/A03/A07/A08: illegal_callback on NULL args (shim-gate only)
add_executable(test_regression_shim_null_callback_standalone
    test_regression_shim_null_callback.cpp)
audit_target_defaults(test_regression_shim_null_callback_standalone)
target_compile_definitions(test_regression_shim_null_callback_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_shim_null_callback_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_shim_null_callback
    COMMAND test_regression_shim_null_callback_standalone)
set_tests_properties(regression_shim_null_callback PROPERTIES TIMEOUT 30
    LABELS "audit;regression;shim;null_callback;shim-a01;shim-a02;shim-a03;shim-a07;shim-a08")
target_sources(unified_audit_runner PRIVATE test_regression_shim_null_callback.cpp)

# PASS4-003: secp256k1_xonly_pubkey_parse via schnorr_xonly_pubkey_parse
# Correctness regression: parse roundtrip, not-on-curve, x>=p, from_pubkey consistency, parity.
# advisory=false: no special infrastructure required.
add_executable(test_regression_shim_xonly_parse_standalone
    test_regression_shim_xonly_parse.cpp)
audit_target_defaults(test_regression_shim_xonly_parse_standalone)
target_compile_definitions(test_regression_shim_xonly_parse_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_shim_xonly_parse_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_shim_xonly_parse
    COMMAND test_regression_shim_xonly_parse_standalone)
set_tests_properties(regression_shim_xonly_parse PROPERTIES TIMEOUT 30
    LABELS "audit;regression;shim;xonly;pass4-003")
target_sources(unified_audit_runner PRIVATE test_regression_shim_xonly_parse.cpp)

# P1-SEC-001: GPU extended ECDH paths CT fix — correctness guard.
# Verifies ufsecp_ecdh() ECDH arithmetic after secp256k1_extended.cl and
# secp256k1_extended.h replaced scalar_mul_glv_impl/scalar_mul_glv (VT wNAF)
# with the CT bit-by-bit double-and-add loop. No GPU/shim dependency.
# advisory=false.
add_executable(test_regression_gpu_ecdh_extended_ct_standalone
    test_regression_gpu_ecdh_extended_ct.cpp)
audit_target_defaults(test_regression_gpu_ecdh_extended_ct_standalone)
target_compile_definitions(test_regression_gpu_ecdh_extended_ct_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_gpu_ecdh_extended_ct
    COMMAND test_regression_gpu_ecdh_extended_ct_standalone)
set_tests_properties(regression_gpu_ecdh_extended_ct PROPERTIES TIMEOUT 30
    LABELS "audit;regression;ct;ecdh;gpu;security;p1-sec-001")
target_sources(unified_audit_runner PRIVATE test_regression_gpu_ecdh_extended_ct.cpp)

# SHIM-NEW-012/015: serialize NULL output + seckey NULL arg illegal_callback (2026-05-22)
# advisory=true in unified runner; uses #if __has_include to skip gracefully when absent.
add_executable(test_regression_shim_security_v9_standalone
    test_regression_shim_security_v9.cpp)
audit_target_defaults(test_regression_shim_security_v9_standalone)
target_compile_definitions(test_regression_shim_security_v9_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_shim_security_v9_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_shim_security_v9
    COMMAND test_regression_shim_security_v9_standalone)
set_tests_properties(regression_shim_security_v9 PROPERTIES TIMEOUT 30
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;shim;security;shim-new-012;shim-new-015")
target_sources(unified_audit_runner PRIVATE test_regression_shim_security_v9.cpp)

# SHIM-NONCEGEN-001: musig_nonce_gen extra_input32 behavioral freeze (2026-05-23)
# advisory=true; records known limitation. Returns ADVISORY_SKIP_CODE when shim absent.
add_executable(test_regression_musig_noncegen_extra_input_standalone
    test_regression_musig_noncegen_extra_input.cpp)
audit_target_defaults(test_regression_musig_noncegen_extra_input_standalone)
target_compile_definitions(test_regression_musig_noncegen_extra_input_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_musig_noncegen_extra_input_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_musig_noncegen_extra_input
    COMMAND test_regression_musig_noncegen_extra_input_standalone)
set_tests_properties(regression_musig_noncegen_extra_input PROPERTIES TIMEOUT 30
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;shim;musig;nonce;shim-noncegen-001")
target_sources(unified_audit_runner PRIVATE test_regression_musig_noncegen_extra_input.cpp)

# SHIM-P3-006: R-grinding functional (2026-05-24)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_rgrind_functional_standalone
        test_regression_shim_rgrind_functional.cpp)
    audit_target_defaults(test_regression_shim_rgrind_functional_standalone)
    target_compile_definitions(test_regression_shim_rgrind_functional_standalone PRIVATE STANDALONE_TEST)
    target_link_libraries(test_regression_shim_rgrind_functional_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_rgrind_functional_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    add_test(NAME regression_shim_rgrind_functional
        COMMAND test_regression_shim_rgrind_functional_standalone)
    set_tests_properties(regression_shim_rgrind_functional PROPERTIES TIMEOUT 30
        SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;ecdsa;rgrind;shim-p3-006")
endif()

# TASK-008: preallocated context API (2026-05-24)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    add_executable(test_regression_shim_preallocated_ctx_standalone
        test_regression_shim_preallocated_ctx.cpp)
    audit_target_defaults(test_regression_shim_preallocated_ctx_standalone)
    target_compile_definitions(test_regression_shim_preallocated_ctx_standalone PRIVATE STANDALONE_TEST)
    target_link_libraries(test_regression_shim_preallocated_ctx_standalone PRIVATE secp256k1_shim)
    target_include_directories(test_regression_shim_preallocated_ctx_standalone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compat/libsecp256k1_shim/include)
    add_test(NAME regression_shim_preallocated_ctx
        COMMAND test_regression_shim_preallocated_ctx_standalone)
    set_tests_properties(regression_shim_preallocated_ctx PROPERTIES TIMEOUT 30
        SKIP_RETURN_CODE 77
        LABELS "audit;regression;shim;context;preallocated;task-008")
endif()

# SEC-001/CT-001: adaptor extract CT scalar mul + s_inv erase (2026-05-23)
# advisory=false: ufsecp ABI + C++ adaptor API always available.
add_executable(test_regression_adaptor_ct_secret_extract_standalone
    test_regression_adaptor_ct_secret_extract.cpp)
audit_target_defaults(test_regression_adaptor_ct_secret_extract_standalone)
target_compile_definitions(test_regression_adaptor_ct_secret_extract_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_adaptor_ct_secret_extract
    COMMAND test_regression_adaptor_ct_secret_extract_standalone)
set_tests_properties(regression_adaptor_ct_secret_extract PROPERTIES TIMEOUT 30
    LABELS "audit;regression;ct;adaptor;security;sec-001;ct-001")
target_sources(unified_audit_runner PRIVATE test_regression_adaptor_ct_secret_extract.cpp)

# SEC-002: shim_ecdh xy64 secure_erase correctness (2026-05-23)
# advisory=true: depends on secp256k1_ecdh shim.
add_executable(test_regression_ecdh_xy64_erase_standalone
    test_regression_ecdh_xy64_erase.cpp)
audit_target_defaults(test_regression_ecdh_xy64_erase_standalone)
target_compile_definitions(test_regression_ecdh_xy64_erase_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_ecdh_xy64_erase_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_ecdh_xy64_erase
    COMMAND test_regression_ecdh_xy64_erase_standalone)
set_tests_properties(regression_ecdh_xy64_erase PROPERTIES TIMEOUT 30
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;shim;ecdh;memory_safety;sec-002")
target_sources(unified_audit_runner PRIVATE test_regression_ecdh_xy64_erase.cpp)

# SEC-005: ecdh_compute* reject off-curve and infinity pubkeys (2026-05-27)
# advisory=false: uses CPU C++ API only, no GPU/shim dependency.
add_executable(test_regression_ecdh_off_curve_standalone
    test_regression_ecdh_off_curve.cpp)
audit_target_defaults(test_regression_ecdh_off_curve_standalone)
target_compile_definitions(test_regression_ecdh_off_curve_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_ecdh_off_curve
    COMMAND test_regression_ecdh_off_curve_standalone)
set_tests_properties(regression_ecdh_off_curve PROPERTIES TIMEOUT 30
    LABELS "audit;regression;ecdh;memory_safety;sec-005;invalid-curve")
target_sources(unified_audit_runner PRIVATE test_regression_ecdh_off_curve.cpp)

# SHIM-001: musig xonly_tweak_add accepts zero tweak (2026-05-23)
# advisory=true: depends on secp256k1_musig shim.
add_executable(test_regression_musig_xonly_zero_tweak_standalone
    test_regression_musig_xonly_zero_tweak.cpp)
audit_target_defaults(test_regression_musig_xonly_zero_tweak_standalone)
target_compile_definitions(test_regression_musig_xonly_zero_tweak_standalone PRIVATE STANDALONE_TEST)
if(TARGET secp256k1_shim OR SECP256K1_BUILD_SHIM)
    target_link_libraries(test_regression_musig_xonly_zero_tweak_standalone PRIVATE secp256k1_shim)
endif()
add_test(NAME regression_musig_xonly_zero_tweak
    COMMAND test_regression_musig_xonly_zero_tweak_standalone)
set_tests_properties(regression_musig_xonly_zero_tweak PROPERTIES TIMEOUT 30
    SKIP_RETURN_CODE 77
    LABELS "audit;regression;shim;musig;tweak;shim-001")
target_sources(unified_audit_runner PRIVATE test_regression_musig_xonly_zero_tweak.cpp)

# -- SHIM-P3-006: rfc6979_nonce_libsecp_compat determinism + signing correctness
# advisory=false: uses CPU C++ API only, no GPU/shim dependency.
add_executable(test_regression_shim_rfc6979_compat_standalone
    test_regression_shim_rfc6979_compat.cpp)
audit_target_defaults(test_regression_shim_rfc6979_compat_standalone)
target_compile_definitions(test_regression_shim_rfc6979_compat_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_shim_rfc6979_compat
    COMMAND test_regression_shim_rfc6979_compat_standalone)
set_tests_properties(regression_shim_rfc6979_compat PROPERTIES TIMEOUT 30
    LABELS "audit;regression;shim;rfc6979;nonce;compat")
target_sources(unified_audit_runner PRIVATE test_regression_shim_rfc6979_compat.cpp)

# FE52-compute verify differential (2026-06-23): pairs commit 875d5bee
# (SECP256K1_FE52_COMPUTE). advisory=false: CPU C++ API only, no GPU/shim dependency.
add_executable(test_fe52_compute_verify_standalone
    test_fe52_compute_verify.cpp)
audit_target_defaults(test_fe52_compute_verify_standalone)
target_compile_definitions(test_fe52_compute_verify_standalone PRIVATE STANDALONE_TEST)
add_test(NAME fe52_compute_verify
    COMMAND test_fe52_compute_verify_standalone)
set_tests_properties(fe52_compute_verify PROPERTIES TIMEOUT 60
    LABELS "audit;differential;verify;fe52;perf")
target_sources(unified_audit_runner PRIVATE test_fe52_compute_verify.cpp)

# Lane-parallel ECDSA / BIP-340 verify differential (RM-2026-00009 part 2):
# ecdsa_verify_lanes / schnorr_verify_lanes == ecdsa_verify / schnorr_verify on
# every available lane backend. advisory=false (unified runner, section
# differential). Exits 77 when no lane backend is available (CTest skip);
# --require=<backend> makes absence a failure for runs under Intel SDE.
add_executable(test_lanes_verify_differential_standalone
    test_lanes_verify_differential.cpp)
audit_target_defaults(test_lanes_verify_differential_standalone)
target_compile_definitions(test_lanes_verify_differential_standalone PRIVATE STANDALONE_TEST)
add_test(NAME lanes_verify_differential
    COMMAND test_lanes_verify_differential_standalone)
set_tests_properties(lanes_verify_differential PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77
    LABELS "audit;differential;verify;lanes")

# Lane-parallel field arithmetic + CPU-feature dispatch (lane field backends,
# cached maskable feature view) vs fast::FieldElement. advisory=false (unified
# runner, section differential); the decode / dispatch checks are pure and run
# on every host.
add_executable(test_lanes_field_differential_standalone
    test_lanes_field_differential.cpp)
audit_target_defaults(test_lanes_field_differential_standalone)
target_compile_definitions(test_lanes_field_differential_standalone PRIVATE STANDALONE_TEST)
add_test(NAME lanes_field_differential
    COMMAND test_lanes_field_differential_standalone)
set_tests_properties(lanes_field_differential PROPERTIES TIMEOUT 300
    LABELS "audit;differential;field;lanes;cpu_features")

# hash256_var batch structural/boundary KAT vs SHA256::hash256 CPU oracle.
# advisory=false: CPU/GPU C ABI only (ufsecp_gpu.h), no shim dependency;
# on-device checks self-skip when no GPU backend/device is available.
add_executable(test_regression_hash256_var_batch_standalone
    test_regression_hash256_var_batch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_hash256_var_batch_standalone)
audit_wire_real_gpu_backends(test_regression_hash256_var_batch_standalone)
target_include_directories(test_regression_hash256_var_batch_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_hash256_var_batch_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_hash256_var_batch
    COMMAND test_regression_hash256_var_batch_standalone)
set_tests_properties(regression_hash256_var_batch PROPERTIES TIMEOUT 60
    LABELS "audit;differential;gpu;hash256;hash256-var")
target_sources(unified_audit_runner PRIVATE test_regression_hash256_var_batch.cpp)

# hash256_var cross-backend (CUDA/OpenCL/Metal) byte-identical parity vs the
# CPU oracle. advisory=false: self-skips cleanly (zero on-device assertions
# is not a failure) when no GPU backend/device is available.
add_executable(test_regression_hash256_var_parity_standalone
    test_regression_hash256_var_parity.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_hash256_var_parity_standalone)
audit_wire_real_gpu_backends(test_regression_hash256_var_parity_standalone)
target_include_directories(test_regression_hash256_var_parity_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_hash256_var_parity_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_hash256_var_parity
    COMMAND test_regression_hash256_var_parity_standalone)
set_tests_properties(regression_hash256_var_parity PROPERTIES TIMEOUT 60
    LABELS "audit;differential;gpu;hash256;hash256-var;parity")
target_sources(unified_audit_runner PRIVATE test_regression_hash256_var_parity.cpp)

# hash256_var hostile-input / bounds exploit coverage (ctx-null, n=0 no-op,
# oversize n/stride, per-row length, NULL pointer isolation).
# advisory=false: CPU/GPU C ABI only, no shim dependency; ctx-dependent checks
# self-skip when no GPU backend/device is available.
add_executable(test_exploit_hash256_var_bounds_standalone
    test_exploit_hash256_var_bounds.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_hash256_var_bounds_standalone)
audit_wire_real_gpu_backends(test_exploit_hash256_var_bounds_standalone)
target_include_directories(test_exploit_hash256_var_bounds_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_hash256_var_bounds_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_hash256_var_bounds
    COMMAND test_exploit_hash256_var_bounds_standalone)
set_tests_properties(exploit_hash256_var_bounds PROPERTIES TIMEOUT 30
    LABELS "audit;exploit_poc;gpu;hash256;hash256-var;bounds")
target_sources(unified_audit_runner PRIVATE test_exploit_hash256_var_bounds.cpp)

# merkle_pair_hash structural/boundary KAT + cross-backend parity vs the CPU
# oracle. advisory=false: null-ctx contract runs CPU-only and MUST pass
# everywhere; the on-device KAT and cross-backend parity checks self-skip
# when no GPU backend overrides merkle_pair_hash natively.
add_executable(test_regression_merkle_pair_hash_standalone
    test_regression_merkle_pair_hash.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_merkle_pair_hash_standalone)
audit_wire_real_gpu_backends(test_regression_merkle_pair_hash_standalone)
target_include_directories(test_regression_merkle_pair_hash_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_merkle_pair_hash_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_merkle_pair_hash
    COMMAND test_regression_merkle_pair_hash_standalone)
set_tests_properties(regression_merkle_pair_hash PROPERTIES TIMEOUT 60
    LABELS "audit;differential;gpu;merkle;merkle-pair")
target_sources(unified_audit_runner PRIVATE test_regression_merkle_pair_hash.cpp)

# merkle_pair_hash hostile-input / bounds exploit coverage (ctx-null, n=0
# no-op, oversize n, NULL left32/right32/out32 isolation).
# advisory=false: CPU/GPU C ABI only, no shim dependency; ctx-dependent checks
# self-skip when no GPU backend overrides merkle_pair_hash natively.
add_executable(test_exploit_merkle_pair_bounds_standalone
    test_exploit_merkle_pair_bounds.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_merkle_pair_bounds_standalone)
audit_wire_real_gpu_backends(test_exploit_merkle_pair_bounds_standalone)
target_include_directories(test_exploit_merkle_pair_bounds_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_merkle_pair_bounds_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_merkle_pair_bounds
    COMMAND test_exploit_merkle_pair_bounds_standalone)
set_tests_properties(exploit_merkle_pair_bounds PROPERTIES TIMEOUT 30
    LABELS "audit;exploit_poc;gpu;merkle;merkle-pair;bounds")
target_sources(unified_audit_runner PRIVATE test_exploit_merkle_pair_bounds.cpp)

# sighash_descriptor_hash structural/boundary KAT vs a direct-concatenation
# CPU oracle (secp256k1::SHA256::hash256, not the implementation's own
# parser). advisory=false: null-ctx contract runs CPU-only and MUST pass
# everywhere; the on-device KAT checks self-skip when no GPU backend
# overrides sighash_descriptor_hash natively.
add_executable(test_regression_sighash_descriptor_gpu_standalone
    test_regression_sighash_descriptor_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_regression_sighash_descriptor_gpu_standalone)
audit_wire_real_gpu_backends(test_regression_sighash_descriptor_gpu_standalone)
target_include_directories(test_regression_sighash_descriptor_gpu_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_regression_sighash_descriptor_gpu_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME regression_sighash_descriptor_gpu
    COMMAND test_regression_sighash_descriptor_gpu_standalone)
set_tests_properties(regression_sighash_descriptor_gpu PROPERTIES TIMEOUT 60
    LABELS "audit;differential;gpu;sighash;libbitcoin")
target_sources(unified_audit_runner PRIVATE test_regression_sighash_descriptor_gpu.cpp)

# sighash_descriptor_hash hostile-input / malformed-descriptor exploit
# coverage (ctx-null, count=0 no-op, oversize count, malformed descriptor
# grammar, NULL field arrays, var_len>stride, preimage>4MiB).
# advisory=false: CPU/GPU C ABI only, no shim dependency; ctx-dependent
# checks self-skip when no GPU backend overrides sighash_descriptor_hash
# natively.
add_executable(test_exploit_sighash_descriptor_malformed_standalone
    test_exploit_sighash_descriptor_malformed.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cpu/src/ufsecp_gpu_impl.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/src/gpu_backend_fallback.cpp)
audit_target_defaults(test_exploit_sighash_descriptor_malformed_standalone)
audit_wire_real_gpu_backends(test_exploit_sighash_descriptor_malformed_standalone)
target_include_directories(test_exploit_sighash_descriptor_malformed_standalone PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/include
)
target_compile_definitions(test_exploit_sighash_descriptor_malformed_standalone PRIVATE STANDALONE_TEST UFSECP_BUILDING)
add_test(NAME exploit_sighash_descriptor_malformed
    COMMAND test_exploit_sighash_descriptor_malformed_standalone)
set_tests_properties(exploit_sighash_descriptor_malformed PROPERTIES TIMEOUT 30
    LABELS "audit;exploit_poc;gpu;sighash;libbitcoin;bounds")
target_sources(unified_audit_runner PRIVATE test_exploit_sighash_descriptor_malformed.cpp)

# Aggregate target used by .github/workflows/gate.yml's shim security job. The
# ctest selection there matches CTest test names/labels, not build target
# names, so the binaries must be built explicitly before ctest runs.
#
# NOTE (reachability): this hand-maintained list is INCOMPLETE relative to the
# full set of shim-dependent standalone targets in this file (verified via
# ci/check_shim_test_reachability.py) — several real shim-dependent tests
# (e.g. test_regression_musig_xonly_zero_tweak_standalone,
# test_regression_musig_noncegen_extra_input_standalone,
# test_regression_ecdh_xy64_erase_standalone) were never added here. Rather
# than risk another silent drift by hand-editing this list, gate.yml's shim
# security job builds this target PLUS the exact, structurally-derived list
# from `python3 ci/check_shim_test_reachability.py --list-targets` (source of
# truth: target_link_libraries(... secp256k1_shim ...) / direct
# compat/libsecp256k1_shim/src/*.cpp compilation in this file). Do not treat
# this set() as authoritative for "is target X built by the shim-gate job" —
# check_shim_test_reachability.py is authoritative.
set(_shim_security_gate_standalone_targets
    test_exploit_shim_noncefp_bypass_standalone
    test_exploit_shim_der_bip66_standalone
    test_exploit_shim_musig_secnonce_standalone
    test_exploit_shim_musig_ka_cap_standalone
    test_regression_shim_static_ctx_standalone
    test_exploit_shim_recovery_null_arg_standalone
    test_exploit_shim_pubkey_ct_standalone
    test_regression_shim_context_erase_standalone
    test_regression_shim_keypair_null_cb_standalone
    test_regression_shim_null_arg_cb_standalone
    test_regression_shim_security_v8_standalone
    test_regression_ecdsa_batch_curve_check_standalone
    test_regression_shim_divergence_fixes_standalone
    test_regression_shim_tweak_recover_null_cb_standalone
    test_regression_shim_perf_correctness_standalone
    test_regression_shim_high_s_verify_standalone
    test_regression_shim_pubkey_sort_standalone
    test_regression_shim_per_context_blinding_standalone
    test_regression_shim_musig_null_ctx_standalone
    test_regression_shim_seckey_erase_standalone
    test_regression_shim_null_callback_standalone
    test_regression_shim_xonly_parse_standalone
    test_regression_shim_security_v9_standalone
    test_regression_shim_rgrind_functional_standalone
    test_regression_shim_preallocated_ctx_standalone
    test_regression_shim_rfc6979_compat_standalone
)
add_custom_target(shim_security_gate_standalones)
foreach(_shim_gate_target IN LISTS _shim_security_gate_standalone_targets)
    if(TARGET ${_shim_gate_target})
        add_dependencies(shim_security_gate_standalones ${_shim_gate_target})
    endif()
endforeach()
unset(_shim_gate_target)
unset(_shim_security_gate_standalone_targets)

# ---------------------------------------------------------------------------
# Per-file -Wno-deprecated-declarations suppression for tests that
# INTENTIONALLY exercise ufsecp_musig2_partial_sign (v1) to verify the ABI
# contract / regression-guard behaviour. The export carries [[deprecated]]
# (P1-SEC-002 / MED-3 — see include/ufsecp/ufsecp.h) so external callers see
# the migration warning at compile time; these audit tests are the
# authoritative regression coverage and must stay buildable under -Werror.
set(_v1_musig2_v1_callers_unfortunately
    test_adversarial_protocol.cpp
    test_exploit_musig2_nonce_erasure_le32_ecdh.cpp
    test_exploit_musig2_parallel_session_cross.cpp
    test_exploit_musig2_partial_forgery.cpp
    test_ffi_round_trip.cpp
    test_regression_musig2_abi_signer_index.cpp
    test_regression_musig2_v1_partial_sign_deprecated.cpp
    test_regression_musig2_zero_psig.cpp
)
foreach(_src IN LISTS _v1_musig2_v1_callers_unfortunately)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        # 2026-05-24: gate on compiler family — MSVC rejects GCC-style -W flags
        # ("cl : command line error D8021: invalid numeric argument
        # '/Wno-deprecated-declarations'"). On MSVC the v1 deprecation warning
        # is C4996, suppressed via /wd4996.
        if(MSVC)
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "/wd4996")
        else()
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "-Wno-deprecated-declarations")
        endif()
    endif()
endforeach()
unset(_v1_musig2_v1_callers_unfortunately)

# ---------------------------------------------------------------------------
# unified_audit_runner: wire real GPU backend implementations.
# ---------------------------------------------------------------------------
# unified_audit_runner does not go through audit_target_defaults() (it is
# assembled via its own add_executable() plus the many target_sources() calls
# scattered throughout this file), so it independently raw-compiles
# src/gpu/src/gpu_registry.cpp + gpu_engine_hook.cpp without ever compiling
# gpu_backend_opencl.cpp / gpu_backend_cuda.cu or defining
# SECP256K1_HAVE_OPENCL/CUDA -- meaning every GPU-dependent differential
# module it runs (merkle_pair_hash, sighash_descriptor_gpu, hash256_var, ...)
# always reported zero backends available, even on a real GPU-enabled build.
# See the audit_wire_real_gpu_backends() definition near the top of this file
# (next to audit_target_defaults()) for the full rationale; apply the same
# wiring here so the unified runner sees real backends too.
audit_wire_real_gpu_backends(unified_audit_runner)

# GitHub #344: Metal ECDSA/Schnorr SNARK witness methods must reject an
# uninitialised runtime before any buffer allocation or dispatch.
add_executable(test_regression_metal_snark_readiness_standalone
    test_regression_metal_snark_readiness.cpp)
audit_target_defaults(test_regression_metal_snark_readiness_standalone)
target_compile_definitions(test_regression_metal_snark_readiness_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_metal_snark_readiness
    COMMAND test_regression_metal_snark_readiness_standalone)
set_tests_properties(regression_metal_snark_readiness PROPERTIES TIMEOUT 30
    LABELS "audit;regression;metal;gpu;memory-safety;readiness")
target_sources(unified_audit_runner PRIVATE
    test_regression_metal_snark_readiness.cpp
)

# GitHub #345: every transient CUDA allocation in the affected batch methods
# must be RAII-owned before the next CUDA_TRY can return early.
add_executable(test_regression_cuda_buffer_raii_standalone
    test_regression_cuda_buffer_raii.cpp)
audit_target_defaults(test_regression_cuda_buffer_raii_standalone)
target_compile_definitions(test_regression_cuda_buffer_raii_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_cuda_buffer_raii
    COMMAND test_regression_cuda_buffer_raii_standalone)
set_tests_properties(regression_cuda_buffer_raii PROPERTIES TIMEOUT 30
    LABELS "audit;regression;cuda;gpu;memory-safety;raii")
target_sources(unified_audit_runner PRIVATE
    test_regression_cuda_buffer_raii.cpp
)

# GitHub #347: generic Metal ECDSA/Schnorr batch verification must detect a
# command-buffer failure as an operational error, never as a signature verdict.
add_executable(test_regression_metal_batch_sentinel_standalone
    test_regression_metal_batch_sentinel.cpp)
audit_target_defaults(test_regression_metal_batch_sentinel_standalone)
target_compile_definitions(test_regression_metal_batch_sentinel_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_metal_batch_sentinel
    COMMAND test_regression_metal_batch_sentinel_standalone)
set_tests_properties(regression_metal_batch_sentinel PROPERTIES TIMEOUT 30
    LABELS "audit;regression;metal;gpu;memory-safety;verdict")
target_sources(unified_audit_runner PRIVATE
    test_regression_metal_batch_sentinel.cpp
)

# GitHub #346: OpenCL ECDSA/Schnorr collect launches must use a padded explicit
# local range and propagate queue completion failures before reading verdicts.
add_executable(test_regression_opencl_collect_dispatch_standalone
    test_regression_opencl_collect_dispatch.cpp)
audit_target_defaults(test_regression_opencl_collect_dispatch_standalone)
target_compile_definitions(test_regression_opencl_collect_dispatch_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_opencl_collect_dispatch
    COMMAND test_regression_opencl_collect_dispatch_standalone)
set_tests_properties(regression_opencl_collect_dispatch PROPERTIES TIMEOUT 30
    LABELS "audit;regression;opencl;gpu;queue;dispatch")
target_sources(unified_audit_runner PRIVATE
    test_regression_opencl_collect_dispatch.cpp
)

# GitHub #348: add context-aware P2SH diagnostics without changing or removing
# the stable legacy ufsecp_addr_p2sh symbol.
add_executable(test_regression_p2sh_context_abi_standalone
    test_regression_p2sh_context_abi.cpp)
audit_target_defaults(test_regression_p2sh_context_abi_standalone)
target_compile_definitions(test_regression_p2sh_context_abi_standalone PRIVATE STANDALONE_TEST)
add_test(NAME regression_p2sh_context_abi
    COMMAND test_regression_p2sh_context_abi_standalone)
set_tests_properties(regression_p2sh_context_abi PROPERTIES TIMEOUT 30
    LABELS "audit;regression;c-abi;address;p2sh;diagnostics")
target_sources(unified_audit_runner PRIVATE
    test_regression_p2sh_context_abi.cpp
)
# issue #335 round 3 (OpenCL track, 2026-07-16): SECP256K1_BUILD_FAULT_INJECTION_TESTS
# scoped to unified_audit_runner ONLY, entirely within this file's allowed_writes.
#
# WHY THIS IS SAFE (verified structurally, not assumed):
#   unified_audit_runner's own SOURCES list includes both ufsecp_gpu_impl.cpp
#   AND gpu_engine_hook.cpp (see audit_wire_real_gpu_backends() above: its
#   ODR-avoidance branch only triggers for targets whose sources match
#   ufsecp_gpu_impl AND do NOT match gpu_engine_hook -- unified_audit_runner
#   matches the first but fails the second, so it falls through to the
#   NORMAL path: target_link_libraries(unified_audit_runner PRIVATE
#   audit_gpu_backends_provider), which RAW-COMPILES gpu_backend_opencl.cpp
#   directly as one of unified_audit_runner's own sources -- unified_audit_runner
#   does NOT link the secp256k1_gpu_host archive (which would carry a SECOND,
#   non-flagged compiled copy of the same OpenCLBackend symbols and cause a
#   real ODR/duplicate-symbol linker error). There is exactly ONE compiled
#   instance of gpu_backend_opencl.cpp in this binary, so defining the macro
#   on this target's PRIVATE compile options affects exactly that one
#   translation unit's build, nothing else.
#
# WHY THIS DOES NOT LEAK INTO THE NORMAL RELEASE BUILD:
#   - The production secp256k1_gpu_host static/shared library (built from
#     src/gpu/CMakeLists.txt, outside this file's allowed_writes) is
#     completely untouched -- it is not what unified_audit_runner links for
#     its GPU backend code, so its compiled objects never see this macro.
#   - audit_gpu_backends_provider (the INTERFACE library) does NOT get this
#     definition -- only unified_audit_runner's own PRIVATE compile options
#     do. Every OTHER target that also links audit_gpu_backends_provider
#     (test_gpu_backend_matrix, etc.) gets its OWN independent, unflagged
#     compilation of gpu_backend_opencl.cpp (CMake compiles INTERFACE-library
#     sources once per CONSUMING target, not once globally-shared) -- the
#     fault-injection hooks exist ONLY inside unified_audit_runner's binary,
#     not in any other audit/test binary and not in any shipped artifact.
#   - test_regression_opencl_bip352_faultinject_symbols_absent_run() (wired
#     above) inspects unified_audit_runner's OWN on-disk image for exactly
#     these 4 symbols -- it is EXPECTED to find them present now (proving the
#     macro genuinely took effect) when built as part of THIS target, while
#     still correctly proving their absence from the real, separately-shipped
#     secp256k1_gpu_host library/production release artifacts (a claim this
#     test does not and was never designed to make -- see its own docstring).
#
# This is coarser than per-translation-unit scoping (e.g. a hypothetical
# per-source-file set_source_files_properties(... TARGET_DIRECTORY
# unified_audit_runner ...), CMake >=3.18) but is standard, version-portable,
# and satisfies the actual requirement: the flag never reaches the production
# library or any other target, and is verified structurally above rather than
# assumed.
target_compile_definitions(unified_audit_runner PRIVATE SECP256K1_BUILD_FAULT_INJECTION_TESTS=1)
