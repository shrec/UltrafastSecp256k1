// ============================================================================
// test_regression_gpu_ct_glv_split_mixed_add.cpp
// ============================================================================
// Regression: the GPU constant-time point layer of OpenCL and Metal
// (DPA hardening of the CT k*G / k*P multipliers).
//
// (1) CT mixed addition, P + (-P).
//     ct_point_add_mixed (src/opencl/kernels/secp256k1_ct_point.cl,
//     src/metal/shaders/secp256k1_ct_point.h) handled P == Q with a CT select
//     but not P == -Q: h == 0, rr != 0 gives z3 = 2*z1*h = 0 with the infinity
//     flag clear, and that Z = 0 value was then treated as a finite point by
//     every later addition and doubling. The fix computes
//         neg_point = h_zero & ~rr_zero & ~p.infinity & ~q.infinity
//     CT-moves the canonical point at infinity into the result under that mask
//     and ORs it into the final flag. CUDA uses the complete Brier-Joye
//     formula, whose Z3 == 0 sets the flag directly (parity check).
//
// (2) CT GLV split.
//     ct_glv_decompose_impl (OpenCL) and ct_glv_decompose (Metal) were stubs
//     -- k1 = k (negated above n/2), k2 = 0 -- so the multipliers, which read
//     only 128-bit halves, dropped the top bits of almost every k. They now
//     compute the Babai-rounded split with the same g1, g2, -b1, -b2 and
//     lambda as the CPU.
//
// No public GPU C ABI entry reaches these functions (ufsecp_gpu.h has no CT
// k*G / k*P / sign op; the ABI k*G and ECDH ops run the variable-time
// multipliers), so this module checks them with no GPU and no vendor
// compiler:
//   MA-1  OpenCL and Metal ct_point_add_mixed: neg_point is h_zero & ~rr_zero
//         with both infinity flags masked out, the canonical infinity is
//         CT-moved into the result under neg_point, neg_point is ORed into
//         the final infinity flag (the last write of it), and the body has no
//         branch
//   MA-2  CUDA ct_point_add_mixed sets the flag from Z3 == 0 (parity)
//   GS-1  the GLV constants in the OpenCL and Metal sources (g1, g2, -b1,
//         -b2, lambda) are the CPU ones; g1/g2 equal the CPU kG1/kG2 read
//         from src/cpu/src/ct_point.cpp
//   GS-2  the OpenCL and Metal split bodies are the real split: two rounded
//         384-bit multiply-shifts by g1 and g2, products with -b1 and -b2,
//         k1 = k - lambda*k2, CT high-half masks with cmov; no branch; the
//         multiply-shift adds the rounding bit (bit 383) as a carry
//   GS-3  the split as the kernels compute it -- emulated limb for limb with
//         the constants extracted from each backend's source -- equals the
//         CPU ct::ct_glv_decompose (k1, k2 and both sign masks) and keeps
//         |k1|, |k2| < 2^128, on GLV-boundary scalars (0, 1, 2, n-1, n-2,
//         lambda, lambda +- 1, -lambda, 2^127, 2^128 +- 1, (n-1)/2,
//         (n+1)/2, a + b*lambda with |a|, |b| near 2^127 in all four sign
//         combinations) and 2048 seeded random scalars
//   NC    negative controls: the pre-fix add (no neg_point) and the pre-fix
//         stub split fail MA-1 / GS-2, and the stub split's halves fail GS-3
//
// Runtime evidence on a device (not CAAS): opencl_audit_runner modules
// ct_add_mixed_neg and ct_glv_scalar_mul.
// ============================================================================

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "secp256k1/ct/point.hpp"
#include "secp256k1/scalar.hpp"

#include "audit_check.hpp"

static int g_pass = 0, g_fail = 0;

namespace {

using secp256k1::fast::Scalar;
using Limbs = std::array<std::uint64_t, 4>;

bool gs_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '_';
}

std::string gs_strip_comments(const std::string& s) {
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

std::string gs_squash(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}

std::string gs_function_body(const std::string& src, const std::string& name) {
    std::size_t pos = 0;
    while ((pos = src.find(name + "(", pos)) != std::string::npos) {
        if (pos > 0 && gs_ident_char(src[pos - 1])) { pos += name.size(); continue; }
        std::size_t i = pos + name.size();
        int depth = 0;
        for (; i < src.size(); ++i) {
            if (src[i] == '(') ++depth;
            else if (src[i] == ')' && --depth == 0) break;
        }
        if (i >= src.size()) return "";
        std::size_t j = i + 1;
        while (j < src.size() && (src[j] == ' ' || src[j] == '\t' || src[j] == '\n'
                                  || src[j] == '\r' || gs_ident_char(src[j]))) ++j;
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

// Hex literals of the brace initializer that follows `decl` (first match).
std::vector<std::uint64_t> gs_initializer_hex(const std::string& src, const std::string& decl) {
    std::vector<std::uint64_t> out;
    std::size_t const p = src.find(decl);
    if (p == std::string::npos) return out;
    std::size_t const b = src.find('{', p);
    if (b == std::string::npos) return out;
    int d = 0;
    std::size_t e = b;
    for (; e < src.size(); ++e) {
        if (src[e] == '{') ++d;
        else if (src[e] == '}' && --d == 0) break;
    }
    for (std::size_t i = b; i + 1 < e; ++i) {
        if (src[i] == '0' && (src[i + 1] == 'x' || src[i + 1] == 'X') && !gs_ident_char(src[i - 1])) {
            out.push_back(std::strtoull(src.c_str() + i, nullptr, 16));
            i += 2;
            while (i < e && std::isxdigit(static_cast<unsigned char>(src[i]))) ++i;
        }
    }
    return out;
}

// Value of `#define NAME 0x...` (0 when absent; `found` reports presence).
std::uint64_t gs_define_hex(const std::string& src, const std::string& name, bool& found) {
    std::string const key = "#define " + name;
    std::size_t p = 0;
    while ((p = src.find(key, p)) != std::string::npos) {
        std::size_t const e = p + key.size();
        if (e < src.size() && gs_ident_char(src[e])) { p = e; continue; }
        std::size_t const h = src.find("0x", e);
        if (h == std::string::npos) break;
        found = true;
        return std::strtoull(src.c_str() + h, nullptr, 16);
    }
    found = false;
    return 0;
}

// 8x32 LE -> 4x64 LE
std::vector<std::uint64_t> gs_join32(const std::vector<std::uint64_t>& v) {
    std::vector<std::uint64_t> out;
    for (std::size_t i = 0; i + 1 < v.size(); i += 2)
        out.push_back((v[i] & 0xFFFFFFFFULL) | ((v[i + 1] & 0xFFFFFFFFULL) << 32));
    return out;
}

// ---- canonical constants (libsecp256k1 / CPU ct_point.cpp) -------------------
const Limbs kG1 = {{ 0xE893209A45DBB031ULL, 0x3DAA8A1471E8CA7FULL,
                     0xE86C90E49284EB15ULL, 0x3086D221A7D46BCDULL }};
const Limbs kG2 = {{ 0x1571B4AE8AC47F71ULL, 0x221208AC9DF506C6ULL,
                     0x6F547FA90ABFE4C4ULL, 0xE4437ED6010E8828ULL }};
const Limbs kMinusB1 = {{ 0x6F547FA90ABFE4C3ULL, 0xE4437ED6010E8828ULL, 0, 0 }};
const Limbs kMinusB2 = {{ 0xD765CDA83DB1562CULL, 0x8A280AC50774346DULL,
                          0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL }};
const Limbs kLambda = {{ 0xDF02967C1B23BD72ULL, 0x122E22EA20816678ULL,
                         0xA5261C028812645AULL, 0x5363AD4CC05C30E0ULL }};
const Limbs kN = {{ 0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL,
                    0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL }};
const Limbs kHalfN = {{ 0xDFE92F46681B20A0ULL, 0x5D576E7357A4501DULL,
                        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL }};

// ---- portable 64x64 -> 128 -------------------------------------------------
void gs_mul64(std::uint64_t a, std::uint64_t b, std::uint64_t& lo, std::uint64_t& hi) {
    std::uint64_t const a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    std::uint64_t const b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    std::uint64_t const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    std::uint64_t const mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// (a * b) >> 384, plus bit 383 added as a carry: the kernels' ct_mul_shift_384.
Limbs gs_mul_shift_384(const Limbs& a, const Limbs& b) {
    std::uint64_t prod[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < 4; ++j) {
            std::uint64_t lo = 0, hi = 0;
            gs_mul64(a[i], b[j], lo, hi);
            std::uint64_t s = lo + prod[i + j];
            std::uint64_t c1 = s < lo ? 1u : 0u;
            std::uint64_t const s2 = s + carry;
            std::uint64_t const c2 = s2 < s ? 1u : 0u;
            prod[i + j] = s2;
            carry = hi + c1 + c2;
        }
        prod[i + 4] = carry;
    }
    Limbs r{};
    r[0] = prod[6] + (prod[5] >> 63);
    r[1] = prod[7] + (r[0] < prod[6] ? 1u : 0u);
    return r;
}

bool gs_le(const Limbs& a, const Limbs& b) {   // a <= b
    for (int i = 3; i >= 0; --i)
        if (a[i] != b[i]) return a[i] < b[i];
    return true;
}

bool gs_below_2_128(const Limbs& a) { return a[2] == 0 && a[3] == 0; }

Scalar gs_s(const Limbs& l) { return Scalar::from_limbs(l); }

struct GsSplit {
    Limbs k1, k2;
    bool k1_neg, k2_neg;
};

// The kernels' ct_glv_decompose with the given constants.
GsSplit gs_gpu_split(const Limbs& k, const Limbs& g1, const Limbs& g2, const Limbs& mb1,
                     const Limbs& mb2, const Limbs& lambda) {
    Scalar const c1 = gs_s(gs_mul_shift_384(k, g1));
    Scalar const c2 = gs_s(gs_mul_shift_384(k, g2));
    Scalar const k2_mod = c1 * gs_s(mb1) + c2 * gs_s(mb2);
    Scalar const k1_mod = gs_s(k) - gs_s(lambda) * k2_mod;
    GsSplit s;
    Limbs const k1m = k1_mod.limbs(), k2m = k2_mod.limbs();
    s.k1_neg = !gs_le(k1m, kHalfN);
    s.k2_neg = !gs_le(k2m, kHalfN);
    s.k1 = s.k1_neg ? k1_mod.negate().limbs() : k1m;
    s.k2 = s.k2_neg ? k2_mod.negate().limbs() : k2m;
    return s;
}

// The pre-fix stub: k1 = k (negated above n/2), k2 = 0.
GsSplit gs_stub_split(const Limbs& k) {
    GsSplit s;
    s.k1_neg = !gs_le(k, kHalfN);
    s.k1 = s.k1_neg ? gs_s(k).negate().limbs() : k;
    s.k2 = Limbs{};
    s.k2_neg = false;
    return s;
}

bool gs_matches_cpu(const GsSplit& g, const Limbs& k, std::string& why) {
    secp256k1::ct::CTGLVDecomposition const c = secp256k1::ct::ct_glv_decompose(gs_s(k));
    if (!gs_below_2_128(g.k1) || !gs_below_2_128(g.k2)) { why = "half >= 2^128"; return false; }
    if (c.k1.limbs() != g.k1 || c.k2.limbs() != g.k2) { why = "halves differ from CPU"; return false; }
    if ((c.k1_neg != 0) != g.k1_neg || (c.k2_neg != 0) != g.k2_neg) { why = "sign masks differ"; return false; }
    // k == (+-k1) + (+-k2)*lambda (mod n)
    Scalar const a = g.k1_neg ? gs_s(g.k1).negate() : gs_s(g.k1);
    Scalar const b = g.k2_neg ? gs_s(g.k2).negate() : gs_s(g.k2);
    if (!(a + b * gs_s(kLambda) == gs_s(k))) { why = "k != k1 + k2*lambda"; return false; }
    return true;
}

// ---- mixed-add body checks -------------------------------------------------
// `acc` is the member accessor of the operands ("->" OpenCL, "." Metal); `res`
// is the result variable ("r->" OpenCL, "result." Metal).
std::vector<std::string> gs_mixed_add_problems(const std::string& body_raw, const std::string& acc,
                                               const std::string& res) {
    std::vector<std::string> p;
    std::string const b = gs_squash(body_raw);
    if (b.empty()) { p.push_back("definition not found"); return p; }
    std::size_t const def = b.find("neg_point=");
    if (def == std::string::npos) {
        p.push_back("no neg_point mask (P + (-P) not handled)");
    } else {
        std::size_t const semi = b.find(';', def);
        std::string const expr = b.substr(def, semi - def);
        const std::string need[] = { "h_zero", "~rr_zero", "~p" + acc + "infinity", "~q" + acc + "infinity" };
        for (auto const& t : need)
            if (expr.find(t) == std::string::npos) p.push_back("neg_point lacks " + t);
    }
    if (b.find("ct_point_cmov(") == std::string::npos
        || b.find(",neg_point);") == std::string::npos)
        p.push_back("the point at infinity is not CT-moved into the result under neg_point");
    std::string const flag = res + "infinity=";
    std::size_t const last = b.rfind(flag);
    if (last == std::string::npos) {
        p.push_back("final infinity flag not written");
    } else {
        std::size_t const semi = b.find(';', last);
        std::string const rhs = b.substr(last + flag.size(), semi - last - flag.size());
        if (rhs.find("|neg_point") == std::string::npos && rhs.find("neg_point|") == std::string::npos)
            p.push_back("neg_point is not ORed into the final infinity flag");
    }
    if (b.find("if(") != std::string::npos) p.push_back("branch in the CT addition");
    return p;
}

// ---- split body checks -----------------------------------------------------
struct GsBackend {
    const char* label;
    const char* scalar_file;
    const char* split_fn;
    const char* mulshift_fn;
    const char* g1_tok;
    const char* g2_tok;
    const char* round_tok;      // rounding bit 383 added as a carry
    const char* mb1_tok;
    const char* mb2_tok;
    const char* lambda_tok;
    const char* high_fn;
    const char* cmov_fn;
};

const GsBackend kGsBackends[] = {
    { "OpenCL", "src/opencl/kernels/secp256k1_ct_scalar.cl", "ct_glv_decompose_impl",
      "ct_mul_shift_384_impl", "GLV_G1", "GLV_G2", "prod[5]>>63", "GLV_MINUS_B1[i]", "GLV_MINUS_B2[i]",
      "GLV_LAMBDA0", "ct_scalar_is_high(", "ct_scalar_cmov(" },
    { "Metal", "src/metal/shaders/secp256k1_ct_scalar.h", "ct_glv_decompose",
      "ct_mul_shift_384", "CT_GLV_G1_METAL", "CT_GLV_G2_METAL", "prod[11]>>31",
      "CT_GLV_MINUS_B1_METAL[i]", "CT_GLV_MINUS_B2_METAL[i]", "CT_GLV_LAMBDA_METAL[i]",
      "ct_scalar_is_high_mask(", "ct_scalar_cmov(" },
};

std::vector<std::string> gs_split_problems(const std::string& body_raw, const std::string& mulshift_raw,
                                           const GsBackend& be) {
    std::vector<std::string> p;
    std::string const b = gs_squash(body_raw);
    if (b.empty()) { p.push_back("definition not found"); return p; }
    std::string const ms = std::string(be.mulshift_fn) + "(";
    std::size_t n_ms = 0, pos = 0;
    while ((pos = b.find(ms, pos)) != std::string::npos) { ++n_ms; pos += ms.size(); }
    if (n_ms != 2) p.push_back("expected two multiply-shifts (c1, c2)");
    if (b.find(std::string(",") + be.g1_tok) == std::string::npos) p.push_back("no multiply-shift by g1");
    if (b.find(std::string(",") + be.g2_tok) == std::string::npos) p.push_back("no multiply-shift by g2");
    if (b.find(be.mb1_tok) == std::string::npos) p.push_back("-b1 not used");
    if (b.find(be.mb2_tok) == std::string::npos) p.push_back("-b2 not used");
    if (b.find(be.lambda_tok) == std::string::npos) p.push_back("lambda not used (k1 = k - lambda*k2)");
    std::size_t hi = 0;
    pos = 0;
    while ((pos = b.find(be.high_fn, pos)) != std::string::npos) { ++hi; pos += 1; }
    if (hi < 2) p.push_back("both halves need a CT high-half mask");
    if (b.find(be.cmov_fn) == std::string::npos) p.push_back("no CT cmov for the shorter form");
    if (b.find("if(") != std::string::npos) p.push_back("branch in the CT split");
    std::string const m = gs_squash(mulshift_raw);
    if (m.empty()) p.push_back(std::string(be.mulshift_fn) + " definition not found");
    else if (m.find(be.round_tok) == std::string::npos)
        p.push_back("multiply-shift does not add the rounding bit 383 as a carry");
    return p;
}

// Pre-fix bodies (comments dropped), for the negative controls.
const char* const kPreFixAddOpenCL =
    "    ulong h_zero = ct_field_is_zero(&h);\n"
    "    ulong rr_zero = ct_field_is_zero(&rr);\n"
    "    ulong same_point = h_zero & rr_zero;\n"
    "    CTJacobianPoint p_dbl;\n"
    "    ct_point_dbl(p, &p_dbl);\n"
    "    ct_point_cmov(r, &p_dbl, same_point & ~p->infinity & ~q->infinity);\n"
    "    ct_point_cmov(r, &q_jac, p->infinity);\n"
    "    ct_point_cmov(r, p, q->infinity);\n"
    "    r->infinity = p->infinity & q->infinity;\n";
const char* const kPreFixAddMetal =
    "    uint h_zero = ct_field_is_zero_mask(h);\n"
    "    uint rr_zero = ct_field_is_zero_mask(rr);\n"
    "    uint same_point = h_zero & rr_zero;\n"
    "    CTJacobianPoint p_dbl = ct_point_dbl(p);\n"
    "    ct_point_cmov(result, p_dbl, same_point & ~p.infinity & ~q.infinity);\n"
    "    ct_point_cmov(result, q_jac, p.infinity);\n"
    "    ct_point_cmov(result, p, q.infinity);\n"
    "    result.infinity = p.infinity & q.infinity;\n"
    "    return result;\n";
const char* const kPreFixSplitOpenCL =
    "    out->k1 = *k;\n"
    "    out->k2.limbs[0] = 0; out->k2.limbs[1] = 0;\n"
    "    out->k2.limbs[2] = 0; out->k2.limbs[3] = 0;\n"
    "    out->k1_neg = ct_scalar_is_high(&out->k1);\n"
    "    Scalar neg_k1;\n"
    "    ct_scalar_neg_impl(&out->k1, &neg_k1);\n"
    "    ct_scalar_cmov(&out->k1, &neg_k1, out->k1_neg);\n"
    "    out->k2_neg = 0;\n";

Limbs gs_limbs_from_u64(std::uint64_t v) { return Limbs{{ v, 0, 0, 0 }}; }

std::uint64_t gs_rng_state = 0x5EED0F6C7A11D5ULL;
std::uint64_t gs_rng() {
    gs_rng_state ^= gs_rng_state << 13;
    gs_rng_state ^= gs_rng_state >> 7;
    gs_rng_state ^= gs_rng_state << 17;
    return gs_rng_state;
}

} // namespace

int test_regression_gpu_ct_glv_split_mixed_add_run() {
    g_pass = 0; g_fail = 0;
    std::printf("======================================================================\n");
    std::printf("  Regression: GPU CT mixed addition P + (-P) and CT GLV split\n");
    std::printf("  (OpenCL / Metal; DPA hardening of the CT multipliers)\n");
    std::printf("======================================================================\n\n");

    // ---- MA-1 / MA-2: mixed addition -------------------------------------
    std::string const ocl_point = gs_strip_comments(audit_read_source_file("src/opencl/kernels/secp256k1_ct_point.cl"));
    std::string const mtl_point = gs_strip_comments(audit_read_source_file("src/metal/shaders/secp256k1_ct_point.h"));
    std::string const cuda_point = gs_strip_comments(audit_read_source_file("src/cuda/include/ct/ct_point.cuh"));
    CHECK(!ocl_point.empty() && !mtl_point.empty() && !cuda_point.empty(),
          "MA-0: OpenCL / Metal / CUDA CT point sources resolve");
    {
        auto const po = gs_mixed_add_problems(gs_function_body(ocl_point, "ct_point_add_mixed"), "->", "r->");
        for (auto const& s : po) std::printf("    OpenCL ct_point_add_mixed: %s\n", s.c_str());
        CHECK(po.empty(), "MA-1: OpenCL ct_point_add_mixed returns the flagged point at infinity for P + (-P), branch-free");
        auto const pm = gs_mixed_add_problems(gs_function_body(mtl_point, "ct_point_add_mixed"), ".", "result.");
        for (auto const& s : pm) std::printf("    Metal ct_point_add_mixed: %s\n", s.c_str());
        CHECK(pm.empty(), "MA-1: Metal ct_point_add_mixed returns the flagged point at infinity for P + (-P), branch-free");
        std::string const cb = gs_squash(gs_function_body(cuda_point, "ct_point_add_mixed"));
        CHECK(cb.find("z3_zero=ct::field_is_zero(&z3);") != std::string::npos
              && cb.find("r->infinity=z3_zero;") != std::string::npos,
              "MA-2: CUDA ct_point_add_mixed (Brier-Joye) flags Z3 == 0, so P + (-P) is the point at infinity");
    }

    // ---- GS-1: constants ---------------------------------------------------
    std::string const ocl_ext = gs_strip_comments(audit_read_source_file("src/opencl/kernels/secp256k1_extended.cl"));
    std::string const ocl_scal = gs_strip_comments(audit_read_source_file("src/opencl/kernels/secp256k1_ct_scalar.cl"));
    std::string const mtl_scal = gs_strip_comments(audit_read_source_file("src/metal/shaders/secp256k1_ct_scalar.h"));
    std::string const cpu_ct = gs_strip_comments(audit_read_source_file("src/cpu/src/ct_point.cpp"));
    CHECK(!ocl_ext.empty() && !ocl_scal.empty() && !mtl_scal.empty() && !cpu_ct.empty(),
          "GS-0: OpenCL / Metal scalar sources and the CPU ct_point.cpp resolve");

    auto to_limbs = [](const std::vector<std::uint64_t>& v) {
        Limbs l{};
        for (std::size_t i = 0; i < 4 && i < v.size(); ++i) l[i] = v[i];
        return l;
    };
    std::vector<std::uint64_t> const cpu_g1 = gs_initializer_hex(cpu_ct, "kG1{");
    std::vector<std::uint64_t> const cpu_g2 = gs_initializer_hex(cpu_ct, "kG2{");
    CHECK(cpu_g1.size() == 4 && cpu_g2.size() == 4 && to_limbs(cpu_g1) == kG1 && to_limbs(cpu_g2) == kG2,
          "GS-1: CPU ct_point.cpp kG1 / kG2 are the canonical g1 / g2");

    struct Consts { Limbs g1, g2, mb1, mb2, lambda; bool ok; };
    Consts oc{};
    {
        auto const g1 = gs_initializer_hex(ocl_ext, "GLV_G1[4]");
        auto const g2 = gs_initializer_hex(ocl_ext, "GLV_G2[4]");
        auto const b1 = gs_initializer_hex(ocl_ext, "GLV_MINUS_B1[4]");
        auto const b2 = gs_initializer_hex(ocl_ext, "GLV_MINUS_B2[4]");
        bool f0 = false, f1 = false, f2 = false, f3 = false;
        Limbs lam = {{ gs_define_hex(ocl_ext, "GLV_LAMBDA0", f0), gs_define_hex(ocl_ext, "GLV_LAMBDA1", f1),
                       gs_define_hex(ocl_ext, "GLV_LAMBDA2", f2), gs_define_hex(ocl_ext, "GLV_LAMBDA3", f3) }};
        oc = { to_limbs(g1), to_limbs(g2), to_limbs(b1), to_limbs(b2), lam,
               g1.size() == 4 && g2.size() == 4 && b1.size() == 4 && b2.size() == 4 && f0 && f1 && f2 && f3 };
    }
    Consts mc{};
    {
        auto const g1 = gs_join32(gs_initializer_hex(mtl_scal, "CT_GLV_G1_METAL[8]"));
        auto const g2 = gs_join32(gs_initializer_hex(mtl_scal, "CT_GLV_G2_METAL[8]"));
        auto const b1 = gs_join32(gs_initializer_hex(mtl_scal, "CT_GLV_MINUS_B1_METAL[8]"));
        auto const b2 = gs_join32(gs_initializer_hex(mtl_scal, "CT_GLV_MINUS_B2_METAL[8]"));
        auto const lm = gs_join32(gs_initializer_hex(mtl_scal, "CT_GLV_LAMBDA_METAL[8]"));
        mc = { to_limbs(g1), to_limbs(g2), to_limbs(b1), to_limbs(b2), to_limbs(lm),
               g1.size() == 4 && g2.size() == 4 && b1.size() == 4 && b2.size() == 4 && lm.size() == 4 };
    }
    const Consts* const cs[2] = { &oc, &mc };
    for (int bi = 0; bi < 2; ++bi) {
        const Consts& c = *cs[bi];
        std::string const lab = kGsBackends[bi].label;
        CHECK(c.ok, "GS-1: " + lab + " GLV constants resolve");
        CHECK(c.g1 == kG1 && c.g2 == kG2, "GS-1: " + lab + " g1 / g2 equal the CPU kG1 / kG2");
        CHECK(c.mb1 == kMinusB1 && c.mb2 == kMinusB2, "GS-1: " + lab + " -b1 / -b2 are the canonical lattice vectors");
        CHECK(c.lambda == kLambda, "GS-1: " + lab + " lambda is the canonical endomorphism scalar");
    }
    // lambda really is a cube root of unity mod n (and so the GLV eigenvalue)
    {
        Scalar const l = gs_s(kLambda);
        CHECK(l * l * l == Scalar::one() && !(l == Scalar::one()),
              "GS-1: lambda^3 == 1 (mod n), lambda != 1");
    }

    // ---- GS-2: split bodies ------------------------------------------------
    const std::string* const scal_src[2] = { &ocl_scal, &mtl_scal };
    for (int bi = 0; bi < 2; ++bi) {
        const GsBackend& be = kGsBackends[bi];
        auto const probs = gs_split_problems(gs_function_body(*scal_src[bi], be.split_fn),
                                             gs_function_body(*scal_src[bi], be.mulshift_fn), be);
        for (auto const& s : probs) std::printf("    %s %s: %s\n", be.label, be.split_fn, s.c_str());
        CHECK(probs.empty(), std::string("GS-2: ") + be.label + " " + be.split_fn
              + " is the rounded Babai split (g1, g2, -b1, -b2, lambda), branch-free");
    }

    // ---- GS-3: emulated split == CPU ct_glv_decompose -----------------------
    std::vector<Limbs> ks;
    Scalar const lam = gs_s(kLambda);
    Scalar const one = Scalar::one();
    Limbs const n_minus_1 = (gs_s(Limbs{}) - one).limbs();
    ks.push_back(Limbs{});
    for (std::uint64_t v : { 1ULL, 2ULL, 3ULL }) ks.push_back(gs_limbs_from_u64(v));
    ks.push_back(n_minus_1);
    ks.push_back((gs_s(Limbs{}) - one - one).limbs());
    ks.push_back(kLambda);
    ks.push_back((lam + one).limbs());
    ks.push_back((lam - one).limbs());
    ks.push_back(lam.negate().limbs());
    ks.push_back(Limbs{{ 0, 0x8000000000000000ULL, 0, 0 }});                       // 2^127
    ks.push_back(Limbs{{ ~0ULL, ~0ULL, 0, 0 }});                                    // 2^128 - 1
    ks.push_back(Limbs{{ 0, 0, 1, 0 }});                                            // 2^128
    ks.push_back(Limbs{{ 1, 0, 1, 0 }});                                            // 2^128 + 1
    ks.push_back(kHalfN);                                                           // (n-1)/2
    ks.push_back((gs_s(kHalfN) + one).limbs());                                     // (n+1)/2
    {
        // a + b*lambda with |a|, |b| near 2^127, every sign combination: the
        // split halves of these sit at maximum length, with both signs.
        Scalar const a = gs_s(Limbs{{ 0x0123456789ABCDEFULL, 0x7FFFFFFFFFFFFFF0ULL, 0, 0 }});
        Scalar const b = gs_s(Limbs{{ 0xFEDCBA9876543210ULL, 0x7FFFFFFFFFFFFF00ULL, 0, 0 }});
        for (int sa = 0; sa < 2; ++sa)
            for (int sb = 0; sb < 2; ++sb) {
                Scalar const aa = sa ? a.negate() : a;
                Scalar const bb = sb ? b.negate() : b;
                ks.push_back((aa + bb * lam).limbs());
            }
    }
    for (int i = 0; i < 2048; ++i) {
        Limbs r = {{ gs_rng(), gs_rng(), gs_rng(), gs_rng() }};
        ks.push_back(gs_s(r).limbs());
    }

    for (int bi = 0; bi < 2; ++bi) {
        const Consts& c = *cs[bi];
        int bad = 0;
        bool seen_k1_neg = false, seen_k2_neg = false, seen_wide = false;
        for (const Limbs& k : ks) {
            GsSplit const g = gs_gpu_split(k, c.g1, c.g2, c.mb1, c.mb2, c.lambda);
            std::string why;
            if (!gs_matches_cpu(g, k, why)) {
                if (bad < 4)
                    std::printf("    %s split mismatch at k = %016llx%016llx%016llx%016llx: %s\n",
                                kGsBackends[bi].label,
                                (unsigned long long)k[3], (unsigned long long)k[2],
                                (unsigned long long)k[1], (unsigned long long)k[0], why.c_str());
                ++bad;
            }
            seen_k1_neg = seen_k1_neg || g.k1_neg;
            seen_k2_neg = seen_k2_neg || g.k2_neg;
            seen_wide = seen_wide || (g.k1[1] >> 62) != 0 || (g.k2[1] >> 62) != 0;
        }
        CHECK(bad == 0, std::string("GS-3: ") + kGsBackends[bi].label + " split == CPU ct_glv_decompose, halves < 2^128, on "
              + std::to_string(ks.size()) + " boundary + seeded scalars");
        CHECK(seen_k1_neg && seen_k2_neg && seen_wide,
              std::string("GS-3: ") + kGsBackends[bi].label
              + " the scalar set reaches negative halves on both sides and halves near 2^128");
    }

    // ---- negative controls --------------------------------------------------
    CHECK(!gs_mixed_add_problems(kPreFixAddOpenCL, "->", "r->").empty(),
          "NC: the pre-fix OpenCL ct_point_add_mixed (no neg_point) is rejected");
    CHECK(!gs_mixed_add_problems(kPreFixAddMetal, ".", "result.").empty(),
          "NC: the pre-fix Metal ct_point_add_mixed (no neg_point) is rejected");
    {
        std::string const live = gs_function_body(ocl_point, "ct_point_add_mixed");
        std::string sq = gs_squash(live);
        std::size_t const at = sq.find("|neg_point;");
        if (at != std::string::npos) sq.erase(at, std::string("|neg_point").size());
        CHECK(at != std::string::npos && !gs_mixed_add_problems(sq, "->", "r->").empty(),
              "NC: the live OpenCL addition with neg_point dropped from the final flag is rejected");
    }
    CHECK(!gs_split_problems(kPreFixSplitOpenCL, gs_function_body(ocl_scal, "ct_mul_shift_384_impl"),
                             kGsBackends[0]).empty(),
          "NC: the pre-fix OpenCL stub split (k1 = k, k2 = 0) is rejected");
    {
        int stub_bad = 0;
        for (const Limbs& k : ks) {
            std::string why;
            if (!gs_matches_cpu(gs_stub_split(k), k, why)) ++stub_bad;
        }
        std::string why_lambda;
        CHECK(stub_bad > 0 && !gs_matches_cpu(gs_stub_split(kLambda), kLambda, why_lambda),
              "NC: the stub split's halves fail GS-3 (lambda: |k1| ~ 2^254)");
    }
    {
        Consts wrong = oc;
        wrong.g2[0] ^= 0x10;
        int bad = 0;
        for (std::size_t i = 0; i < 64 && i < ks.size(); ++i) {
            std::string why;
            if (!gs_matches_cpu(gs_gpu_split(ks[i], wrong.g1, wrong.g2, wrong.mb1, wrong.mb2, wrong.lambda),
                                ks[i], why)) ++bad;
        }
        CHECK(bad > 0 && wrong.g2 != kG2, "NC: a one-bit change in g2 fails GS-1 and GS-3");
    }

    std::printf("\n[regression_gpu_ct_glv_split_mixed_add] %d/%d checks passed\n",
                g_pass, g_pass + g_fail);
    return (g_fail > 0) ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() {
    return test_regression_gpu_ct_glv_split_mixed_add_run();
}
#endif
