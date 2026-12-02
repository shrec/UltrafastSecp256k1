// ============================================================================
// test_regression_gpu_ct_signer_zero_key.cpp
// ============================================================================
// Regression: every GPU constant-time signer rejects a zero private key.
//
// The OpenCL CT BIP-340 signer ct_schnorr_sign_impl signed with d = 0 and
// returned success (a zero key gives P = O and a signature that verifies for
// nobody); the CPU signer and the OpenCL ECDSA signer reject that key. The fix
// folds ct_scalar_is_zero(priv) into the signer's single final CT verdict, next
// to k' == 0, s == 0 and R.x == 0. BIP-340 and ECDSA both require 0 < d < n.
//
// The GPU batch-sign kernels write the signer's return value straight into the
// per-slot success flag and copy the signature out only on success (GPU
// guardrail 9: a failed slot is all-zero with its flag cleared), so the signer
// verdict IS the slot verdict. No public GPU C ABI entry signs (ufsecp_gpu.h
// has no sign op), so the kernels cannot be driven from here; this module
// checks the signers themselves, from source, with no GPU and no vendor
// compiler (comments stripped, whitespace ignored).
//
// For each CT signer of each backend, ZK-1 requires that the private-key
// parameter is tested for zero AND that the test reaches the return value:
//   * a direct branch:  if (<is_zero>(<key>)) return ...;
//   * a CT mask folded into the final verdict:
//         m = <is_zero>(<key>);  ...  if ((... | m ...) != 0) return 0;
//   * a limb loop:      if (<key>.limbs[j] != 0) z = 0; ... if (z) return ...;
// A mask that is computed but never reaches a return does not count.
//
//   ZK-0  every signer source resolves and every signer definition is found
//   ZK-1  OpenCL ct_ecdsa_sign_impl, ct_schnorr_sign_impl,
//         ecdsa_sign_recoverable_impl (recovery), and the extended.cl
//         ecdsa_sign_impl / schnorr_sign_impl / ecdsa_sign_recoverable_impl
//         that the ecdsa_sign / schnorr_sign __kernels call;
//         CUDA ct_ecdsa_sign, ct_ecdsa_sign_recoverable, ct_schnorr_sign
//         (what ecdsa_sign_batch_kernel / schnorr_sign_batch_kernel call),
//         ecdsa_sign_recoverable (recovery), ecdsa_sign, ecdsa_sign_hedged,
//         schnorr_sign;
//         Metal ct_ecdsa_sign_metal, ct_schnorr_sign_metal (what
//         ecdsa_sign_batch / schnorr_sign_batch call),
//         ct_ecdsa_sign_recoverable_metal, ecdsa_sign_recoverable_metal
//         (recovery) -- each rejects a zero key
//   ZK-2  negative controls: the scan rejects the OpenCL ct_schnorr_sign_impl
//         as it was before the fix (no d_zero), a body whose zero mask is
//         computed but left out of the verdict, and a body with the guard
//         removed -- so ZK-1 cannot pass vacuously
//
// Runtime evidence on a device (not CAAS): opencl_audit_runner modules
// fuzz_schnorr_zero / fuzz_ecdsa_zero.
// ============================================================================

#include <cstdio>
#include <string>
#include <vector>

#include "audit_check.hpp"

static int g_pass = 0, g_fail = 0;

namespace {

bool zk_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '_';
}

// Comments removed, string / char literals kept, newlines kept.
std::string zk_strip_comments(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    enum { CODE, LINE, BLOCK, STR, CHR } st = CODE;
    for (std::size_t i = 0; i < s.size(); ++i) {
        char const c = s[i];
        char const n = (i + 1 < s.size()) ? s[i + 1] : '\0';
        switch (st) {
        case CODE:
            if (c == '/' && n == '/') { st = LINE; ++i; }
            else if (c == '/' && n == '*') { st = BLOCK; ++i; out += ' '; }
            else {
                if (c == '"') st = STR;
                else if (c == '\'') st = CHR;
                out += c;
            }
            break;
        case LINE:
            if (c == '\n') { st = CODE; out += c; }
            break;
        case BLOCK:
            if (c == '*' && n == '/') { st = CODE; ++i; }
            else if (c == '\n') out += c;
            break;
        case STR:
        case CHR:
            out += c;
            if (c == '\\' && n != '\0') { out += n; ++i; }
            else if ((st == STR && c == '"') || (st == CHR && c == '\'')) st = CODE;
            break;
        }
    }
    return out;
}

std::string zk_squash(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}

// Body of the first DEFINITION of `name` (calls and declarations are skipped:
// the parameter list must be followed by '{').
std::string zk_function_body(const std::string& src, const std::string& name) {
    std::size_t pos = 0;
    while ((pos = src.find(name + "(", pos)) != std::string::npos) {
        if (pos > 0 && zk_ident_char(src[pos - 1])) { pos += name.size(); continue; }
        std::size_t i = pos + name.size();
        int depth = 0;
        for (; i < src.size(); ++i) {
            if (src[i] == '(') ++depth;
            else if (src[i] == ')' && --depth == 0) break;
        }
        if (i >= src.size()) return "";
        std::size_t j = i + 1;
        while (j < src.size() && (src[j] == ' ' || src[j] == '\t' || src[j] == '\n'
                                  || src[j] == '\r' || zk_ident_char(src[j]))) ++j;
        if (j < src.size() && src[j] == '{') {
            int d = 0;
            std::size_t k = j;
            for (; k < src.size(); ++k) {
                if (src[k] == '{') ++d;
                else if (src[k] == '}' && --d == 0) break;
            }
            if (k >= src.size()) return "";
            return src.substr(j + 1, k - j - 1);
        }
        pos = i;
    }
    return "";
}

// True when `tok` occurs in `hay` as a whole identifier.
bool zk_has_token(const std::string& hay, const std::string& tok) {
    std::size_t pos = 0;
    while ((pos = hay.find(tok, pos)) != std::string::npos) {
        bool const left = pos == 0 || !zk_ident_char(hay[pos - 1]);
        std::size_t const e = pos + tok.size();
        bool const right = e >= hay.size() || !zk_ident_char(hay[e]);
        if (left && right) return true;
        pos = e;
    }
    return false;
}

// Conditions of every `if (cond) return` in a squashed body.
std::vector<std::string> zk_returning_conditions(const std::string& b) {
    std::vector<std::string> out;
    std::size_t pos = 0;
    while ((pos = b.find("if(", pos)) != std::string::npos) {
        if (pos > 0 && zk_ident_char(b[pos - 1])) { pos += 3; continue; }
        std::size_t i = pos + 2;
        int depth = 0;
        std::size_t k = i;
        for (; k < b.size(); ++k) {
            if (b[k] == '(') ++depth;
            else if (b[k] == ')' && --depth == 0) break;
        }
        if (k >= b.size()) break;
        if (b.compare(k + 1, 6, "return") == 0)
            out.push_back(b.substr(i + 1, k - i - 1));
        pos = k;
    }
    return out;
}

const char* const kZeroFns[] = {
    "ct_scalar_is_zero", "ct_scalar_is_zero_mask", "scalar256_is_zero",
    "scalar_is_zero", "secp256k1::cuda::scalar_is_zero",
};

// Does the signer body reject a zero `key` on a path that reaches a return?
bool zk_rejects_zero_key(const std::string& body_raw, const std::string& key) {
    std::string const b = zk_squash(body_raw);
    if (b.empty()) return false;
    std::vector<std::string> const conds = zk_returning_conditions(b);

    for (const char* fn : kZeroFns) {
        std::string const call = std::string(fn) + "(" + key + ")";
        std::size_t const cpos = b.find(call);
        if (cpos == std::string::npos) continue;
        if (cpos > 0 && zk_ident_char(b[cpos - 1])) continue;  // e.g. ct_scalar_is_zero vs scalar_is_zero
        // (a) direct branch: the call itself is (part of) a returning condition
        for (auto const& c : conds)
            if (c.find(call) != std::string::npos) return true;
        // (b) mask variable: `<var>=<call>;` and <var> in a returning condition.
        // Whitespace is squashed, so a declaration `ulong d_zero = ...` reads
        // `ulongd_zero=`: every identifier suffix of that run is a candidate,
        // and a candidate counts only as a whole token of the condition.
        std::size_t const eq = (cpos > 0 && b[cpos - 1] == '=') ? cpos - 1 : std::string::npos;
        if (eq != std::string::npos) {
            std::size_t s = eq;
            while (s > 0 && zk_ident_char(b[s - 1])) --s;
            for (std::size_t v = s; v < eq; ++v) {
                char const lead = b[v];
                if (!((lead >= 'a' && lead <= 'z') || (lead >= 'A' && lead <= 'Z') || lead == '_')) continue;
                std::string const var = b.substr(v, eq - v);
                for (auto const& c : conds)
                    if (zk_has_token(c, var)) return true;
            }
        }
    }
    // (c) limb loop: `if(<key>-><limbs>[..]!=0)<z>=...;` then `if(<z>)return`
    const char* const accessors[] = { "->limbs[", ".limbs[" };
    for (const char* acc : accessors) {
        std::string const head = "if(" + key + acc;
        std::size_t p = b.find(head);
        if (p == std::string::npos) continue;
        std::size_t const close = b.find(")", p + head.size());
        if (close == std::string::npos || b.compare(close - 3, 3, "!=0") != 0) continue;
        std::size_t const eq = b.find('=', close + 1);
        if (eq == std::string::npos) continue;
        std::string const var = b.substr(close + 1, eq - close - 1);
        if (var.empty()) continue;
        for (auto const& c : conds)
            if (c == var) return true;
    }
    return false;
}

struct ZkSigner {
    const char* backend;
    const char* file;
    const char* name;
    const char* key;
};

const ZkSigner kSigners[] = {
    { "OpenCL", "src/opencl/kernels/secp256k1_ct_sign.cl",  "ct_ecdsa_sign_impl",              "priv" },
    { "OpenCL", "src/opencl/kernels/secp256k1_ct_sign.cl",  "ct_schnorr_sign_impl",            "priv" },
    { "OpenCL", "src/opencl/kernels/secp256k1_recovery.cl", "ecdsa_sign_recoverable_impl",     "private_key" },
    { "CUDA",   "src/cuda/include/ct/ct_sign.cuh",          "ct_ecdsa_sign",                   "private_key" },
    { "CUDA",   "src/cuda/include/ct/ct_sign.cuh",          "ct_ecdsa_sign_recoverable",       "private_key" },
    { "CUDA",   "src/cuda/include/ct/ct_sign.cuh",          "ct_schnorr_sign",                 "private_key" },
    { "CUDA",   "src/cuda/include/recovery.cuh",            "ecdsa_sign_recoverable",          "private_key" },
    { "Metal",  "src/metal/shaders/secp256k1_ct_sign.h",    "ct_ecdsa_sign_metal",             "priv" },
    { "Metal",  "src/metal/shaders/secp256k1_ct_sign.h",    "ct_ecdsa_sign_recoverable_metal", "priv" },
    { "Metal",  "src/metal/shaders/secp256k1_ct_sign.h",    "ct_schnorr_sign_metal",           "priv" },
    { "Metal",  "src/metal/shaders/secp256k1_recovery.h",   "ecdsa_sign_recoverable_metal",    "private_key" },
    // Signers the non-CT-kernel batch builds call (OpenCL ecdsa_sign / schnorr_sign
    // __kernels without SECP256K1_CT_SIGN_KERNELS; the CUDA library signers); they
    // run CT k*G inside and must reject d == 0 the same way.
    { "OpenCL", "src/opencl/kernels/secp256k1_extended.cl", "ecdsa_sign_impl",                 "priv" },
    { "OpenCL", "src/opencl/kernels/secp256k1_extended.cl", "schnorr_sign_impl",               "priv" },
    { "OpenCL", "src/opencl/kernels/secp256k1_extended.cl", "ecdsa_sign_recoverable_impl",     "priv" },
    { "CUDA",   "src/cuda/include/ecdsa.cuh",               "ecdsa_sign",                      "private_key" },
    { "CUDA",   "src/cuda/include/ecdsa.cuh",               "ecdsa_sign_hedged",               "private_key" },
    { "CUDA",   "src/cuda/include/schnorr.cuh",             "schnorr_sign",                    "private_key" },
};

// ct_schnorr_sign_impl's verdict before the fix: k' == 0, s == 0, R.x == 0 --
// the private key is never tested.
const char* const kPreFixSchnorrVerdict =
    "    ulong k_zero = ct_scalar_is_zero(&k_prime);\n"
    "    ulong s_zero = ct_scalar_is_zero(&s);\n"
    "    uint r_or = 0u;\n"
    "    for (int _i = 0; _i < 32; ++_i) r_or |= (uint)rx_bytes[_i];\n"
    "    ulong r_zero = ct_is_zero_mask((ulong)r_or);\n"
    "    if ((k_zero | s_zero | r_zero) != 0) return 0;\n"
    "    return 1;\n";

// The zero mask computed but left out of the verdict.
const char* const kMaskNotInVerdict =
    "    ulong s_zero = ct_scalar_is_zero(&s);\n"
    "    ulong d_zero = ct_scalar_is_zero(priv);\n"
    "    if ((k_zero | s_zero | r_zero) != 0) return 0;\n"
    "    return 1;\n";

std::string zk_replace_all(std::string s, const std::string& from, const std::string& to) {
    std::size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

} // namespace

int test_regression_gpu_ct_signer_zero_key_run() {
    g_pass = 0; g_fail = 0;
    std::printf("======================================================================\n");
    std::printf("  Regression: GPU CT signers reject a zero private key\n");
    std::printf("======================================================================\n\n");

    std::string ocl_schnorr_body;
    for (const ZkSigner& s : kSigners) {
        std::string const src = zk_strip_comments(audit_read_source_file(s.file));
        CHECK(!src.empty(), std::string("ZK-0: ") + s.file + " resolves");
        std::string const body = zk_function_body(src, s.name);
        CHECK(!body.empty(), std::string("ZK-0: ") + s.backend + " " + s.name + " definition found");
        if (body.empty()) continue;
        if (std::string(s.name) == "ct_schnorr_sign_impl") ocl_schnorr_body = body;
        bool const ok = zk_rejects_zero_key(body, s.key);
        std::printf("  [%s] %-34s %s\n", s.backend, s.name, ok ? "rejects d == 0" : "ACCEPTS d == 0");
        CHECK(ok, std::string("ZK-1: ") + s.backend + " " + s.name
              + " (" + s.file + ") tests the private key for zero and returns failure");
    }

    // ZK-2: negative controls
    CHECK(!zk_rejects_zero_key(kPreFixSchnorrVerdict, "priv"),
          "ZK-2: the pre-fix ct_schnorr_sign_impl verdict (no d_zero) is rejected");
    CHECK(!zk_rejects_zero_key(kMaskNotInVerdict, "priv"),
          "ZK-2: a zero mask computed but left out of the verdict is rejected");
    CHECK(zk_rejects_zero_key("ulong d_zero = ct_scalar_is_zero(priv);\n"
                              "if ((k_zero | d_zero) != 0) return 0;\n", "priv"),
          "ZK-2: positive control -- a zero mask inside the verdict is accepted");
    CHECK(!ocl_schnorr_body.empty(), "ZK-2: live OpenCL ct_schnorr_sign_impl body available");
    if (!ocl_schnorr_body.empty()) {
        std::string const stripped = zk_replace_all(
            zk_replace_all(zk_squash(ocl_schnorr_body), "ulongd_zero=ct_scalar_is_zero(priv);", ""),
            "|d_zero", "");
        CHECK(zk_rejects_zero_key(ocl_schnorr_body, "priv") && !zk_rejects_zero_key(stripped, "priv"),
              "ZK-2: the live OpenCL ct_schnorr_sign_impl with the d_zero guard removed is rejected");
    }
    CHECK(!zk_rejects_zero_key("if (scalar_is_zero(&k)) return false;\nreturn true;\n", "private_key"),
          "ZK-2: a zero test on another scalar (the nonce) does not count as the key guard");

    std::printf("\n[regression_gpu_ct_signer_zero_key] %d/%d checks passed\n",
                g_pass, g_pass + g_fail);
    return (g_fail > 0) ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() {
    return test_regression_gpu_ct_signer_zero_key_run();
}
#endif
