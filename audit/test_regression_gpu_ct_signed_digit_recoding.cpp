// ============================================================================
// test_regression_gpu_ct_signed_digit_recoding.cpp
// ============================================================================
// Regression: DPA hardening, CPU-parity signed-digit recoding for the GPU
// constant-time scalar multipliers.
//
// The CUDA, OpenCL and Metal CT k*G and k*P multipliers used unsigned 4-bit
// windows over the GLV halves of k. Table entry 0 was the identity with
// all-zero coordinates and the accumulator started at the point at infinity
// (X = Y = Z = 0). While the leading digits of k1/k2 were zero, every doubling
// and addition ran on all-zero operands, and every zero digit added the
// all-zero entry: a constant instruction trace whose operand values depend on
// the secret digits.
//
// They now port scalar_mul_jac (src/cpu/src/ct_point.cpp): s = (k + K_CONST)/2,
// CT GLV split of s, v_i = s_i + 2^128, 26 groups of 5 bits read as odd nonzero
// digits, 16-entry odd-multiple tables with CT conditional negation, and the
// accumulator seeded from the first lookup.
//
// What this module checks, with no GPU and no vendor compiler (source scan,
// comments stripped):
//   SDR-1  the six CT point/scalar sources of the three backends resolve
//   SDR-2  no CT multiplier (CUDA ct_generator_mul / ct_scalar_mul /
//          ct_scalar_mul_varbase, OpenCL ct_generator_mul_impl /
//          ct_scalar_mul_point, Metal ct_generator_mul_metal /
//          ct_scalar_mul_point) seeds an accumulator with the point at
//          infinity, builds an identity or zero-coordinate table entry, or
//          uses the identity-padded unsigned-window lookup; each one applies
//          the signed-digit recoding and an odd-multiple signed lookup
//   SDR-3  the recoding function applies the K_CONST transform (add K_CONST,
//          halve, CT GLV split, ct_glv_make_v on both halves), K_CONST equals
//          the CPU scalar_mul_jac K_CONST on all three backends, and the
//          window constants are the CPU ones (5-bit groups, 16 odd multiples,
//          26 groups)
//   SDR-4  the OpenCL / Metal CT halving keeps the carry of a + n
//   SDR-5  the constant odd-multiple tables of G and lambda*G are identical
//          across CUDA, OpenCL and Metal, start at G, have no zero coordinate
//          and no repeated x, lie on y^2 = x^3 + 7, and lambda-table entries
//          are (beta*x, y) of the G-table entries; the old identity-padded
//          tables are gone, including the Metal test reference
//   SDR-6  negative controls: the same scans FAIL on the old pattern, on a
//          real multiplier with an infinity seed inserted, on a real one with
//          the recoding call removed, on a halving without the carry and on a
//          table with one flipped limb -- so SDR-2..5 cannot pass vacuously
// What this does NOT check: arithmetic results. The CUDA gpu_audit_runner
// module ct_signed_digit and the OpenCL opencl_audit_runner module
// ct_glv_scalar_mul compare CT k*G / k*P against the variable-time path on
// edge and random scalars on a device.
// ============================================================================

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "audit_check.hpp"

static int g_pass = 0, g_fail = 0;

namespace {

bool sdr_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '_';
}

// Comments removed, string / char literals kept, newlines kept.
std::string sdr_strip_comments(const std::string& s) {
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

// Whitespace removed, so token checks do not depend on formatting.
std::string sdr_squash(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out += c;
    return out;
}

std::size_t sdr_count(const std::string& hay, const std::string& needle) {
    std::size_t n = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) { ++n; pos += needle.size(); }
    return n;
}

// Text between the outer braces of the first DEFINITION of `name` (a call or a
// declaration is skipped: the closing parenthesis must be followed by '{').
std::string sdr_function_body(const std::string& src, const std::string& name) {
    std::size_t pos = 0;
    while ((pos = src.find(name + "(", pos)) != std::string::npos) {
        if (pos > 0 && sdr_ident_char(src[pos - 1])) { pos += name.size(); continue; }
        std::size_t i = pos + name.size();
        int depth = 0;
        for (; i < src.size(); ++i) {
            if (src[i] == '(') ++depth;
            else if (src[i] == ')' && --depth == 0) break;
        }
        if (i >= src.size()) return "";
        std::size_t j = i + 1;
        // Skip whitespace and trailing specifiers such as noexcept / const.
        while (j < src.size() && (std::isspace(static_cast<unsigned char>(src[j]))
                                  || sdr_ident_char(src[j]))) ++j;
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

// Hex literals of the brace initializer that follows `decl`.
std::vector<std::uint64_t> sdr_initializer_hex(const std::string& src, const std::string& decl) {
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
        if (src[i] == '0' && (src[i + 1] == 'x' || src[i + 1] == 'X') && !sdr_ident_char(src[i - 1])) {
            out.push_back(std::strtoull(src.c_str() + i, nullptr, 16));
            i += 2;
            while (i < e && std::isxdigit(static_cast<unsigned char>(src[i]))) ++i;
        }
    }
    return out;
}

// 8x32 LE (Metal) -> 4x64 LE
std::vector<std::uint64_t> sdr_join32(const std::vector<std::uint64_t>& v) {
    std::vector<std::uint64_t> out;
    for (std::size_t i = 0; i + 1 < v.size(); i += 2)
        out.push_back((v[i] & 0xFFFFFFFFULL) | ((v[i + 1] & 0xFFFFFFFFULL) << 32));
    return out;
}

// --- Arithmetic mod p = 2^256 - 2^32 - 977, 32-bit limbs (portable) ----------
using Fe = std::vector<std::uint32_t>;   // 8 limbs, LE

const std::uint32_t kP[8] = { 0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                              0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

bool fe_geq_p(const Fe& v) {
    for (int i = 7; i >= 0; --i) {
        if (v[i] != kP[i]) return v[i] > kP[i];
    }
    return true;
}

void fe_reduce(Fe& v) {
    while (v.size() > 8) {
        // L + H * 2^256 == L + H * (2^32 + 977)  (mod p)
        Fe r(v.size() + 4, 0);
        auto add_at = [&r](std::size_t idx, std::uint64_t val) {
            while (val != 0) {
                std::uint64_t const s = static_cast<std::uint64_t>(r[idx]) + (val & 0xFFFFFFFFULL);
                r[idx] = static_cast<std::uint32_t>(s);
                val = (val >> 32) + (s >> 32);
                ++idx;
            }
        };
        for (std::size_t i = 0; i < 8; ++i) add_at(i, v[i]);
        for (std::size_t i = 8; i < v.size(); ++i) {
            add_at(i - 8, static_cast<std::uint64_t>(v[i]) * 977u);
            add_at(i - 7, v[i]);
        }
        while (r.size() > 8 && r.back() == 0) r.pop_back();
        v = r;
    }
    v.resize(8, 0);
    while (fe_geq_p(v)) {
        std::int64_t borrow = 0;
        for (int i = 0; i < 8; ++i) {
            std::int64_t const d = static_cast<std::int64_t>(v[i]) - kP[i] - borrow;
            borrow = d < 0 ? 1 : 0;
            v[i] = static_cast<std::uint32_t>(d + (borrow << 32));
        }
    }
}

Fe fe_from64(const std::uint64_t* l) {
    Fe v(8);
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = static_cast<std::uint32_t>(l[i]);
        v[2 * i + 1] = static_cast<std::uint32_t>(l[i] >> 32);
    }
    return v;
}

Fe fe_mul(const Fe& a, const Fe& b) {
    Fe t(16, 0);
    for (int i = 0; i < 8; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < 8; ++j) {
            std::uint64_t const cur = static_cast<std::uint64_t>(t[i + j])
                + static_cast<std::uint64_t>(a[i]) * b[j] + carry;
            t[i + j] = static_cast<std::uint32_t>(cur);
            carry = cur >> 32;
        }
        t[i + 8] = static_cast<std::uint32_t>(carry);
    }
    fe_reduce(t);
    return t;
}

Fe fe_add_small(const Fe& a, std::uint32_t k) {
    Fe t(a);
    t.push_back(0);
    std::uint64_t carry = k;
    for (std::size_t i = 0; i < t.size() && carry != 0; ++i) {
        std::uint64_t const s = static_cast<std::uint64_t>(t[i]) + carry;
        t[i] = static_cast<std::uint32_t>(s);
        carry = s >> 32;
    }
    fe_reduce(t);
    return t;
}

const std::uint64_t kGx[4] = { 0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL,
                               0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL };
const std::uint64_t kGy[4] = { 0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL,
                               0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL };
const std::uint64_t kBeta[4] = { 0xC1396C28719501EEULL, 0x9CF0497512F58995ULL,
                                 0x6E64479EAC3434E9ULL, 0x7AE96A2B657C0710ULL };

// Problems with one backend's (G table, lambda*G table), 16 x (4 X + 4 Y) limbs.
std::vector<std::string> sdr_table_problems(const std::vector<std::uint64_t>& g,
                                            const std::vector<std::uint64_t>& lg) {
    std::vector<std::string> p;
    if (g.size() != 128 || lg.size() != 128) {
        p.push_back("odd-multiple tables must hold 16 entries of 8 limbs");
        return p;
    }
    for (int j = 0; j < 4; ++j) {
        if (g[j] != kGx[j] || g[4 + j] != kGy[j]) { p.push_back("entry 0 of the G table is not G"); break; }
    }
    Fe const beta = fe_from64(kBeta);
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t* e = &g[8 * i];
        const std::uint64_t* f = &lg[8 * i];
        std::uint64_t const zx = e[0] | e[1] | e[2] | e[3];
        std::uint64_t const zy = e[4] | e[5] | e[6] | e[7];
        if (zx == 0 || zy == 0) p.push_back("G table entry " + std::to_string(i) + " has a zero coordinate");
        Fe const x = fe_from64(e), y = fe_from64(e + 4);
        Fe const rhs = fe_add_small(fe_mul(fe_mul(x, x), x), 7);
        if (fe_mul(y, y) != rhs) p.push_back("G table entry " + std::to_string(i) + " is not on the curve");
        if (fe_mul(beta, x) != fe_from64(f) || fe_from64(f + 4) != y)
            p.push_back("lambda table entry " + std::to_string(i) + " is not (beta*x, y)");
        for (int k = 0; k < i; ++k) {
            const std::uint64_t* o = &g[8 * k];
            if (o[0] == e[0] && o[1] == e[1] && o[2] == e[2] && o[3] == e[3])
                p.push_back("G table entries " + std::to_string(k) + " and " + std::to_string(i) + " share x");
        }
    }
    return p;
}

// Problems with one multiplier body (raw, comments already stripped).
std::vector<std::string> sdr_multiplier_problems(const std::string& body_raw,
                                                 const std::string& recode_call,
                                                 const std::string& delegate_call) {
    std::vector<std::string> p;
    std::string const b = sdr_squash(body_raw);
    if (b.empty()) { p.push_back("definition not found"); return p; }
    const char* const seeds[] = { "ct_point_set_infinity(", "ct_point_infinity(" };
    for (const char* s : seeds)
        if (b.find(s) != std::string::npos)
            p.push_back(std::string("accumulator seeded with the point at infinity: ") + s);
    const char* const identity[] = { "field_set_zero(", "field_zero(", "infinity=~",
                                     "infinity=0xFFFFFFFF", "infinity=0xffffffff",
                                     "ct_affine_table_lookup(" };
    for (const char* s : identity)
        if (b.find(s) != std::string::npos)
            p.push_back(std::string("identity / zero-coordinate table entry: ") + s);
    if (!delegate_call.empty()) {
        if (b.find(delegate_call) == std::string::npos)
            p.push_back("does not run the shared signed-digit multiplier " + delegate_call);
        return p;
    }
    if (b.find(recode_call) == std::string::npos)
        p.push_back("K_CONST signed-digit recoding not applied (" + recode_call + " missing)");
    if (b.find("ct_sd_table_lookup(") == std::string::npos
        && b.find("ct_sd_const_table_lookup(") == std::string::npos)
        p.push_back("no odd-multiple signed-digit lookup");
    if (b.find("ct_glv_decompose") != std::string::npos)
        p.push_back("GLV split of k itself (unsigned windows) instead of the recoded s");
    return p;
}

struct SdrMultiplier { const char* name; const char* delegate_call; };

struct SdrBackend {
    const char* label;
    const char* point_file;
    const char* scalar_file;
    const char* recode_fn;
    const char* recode_call;
    const char* add_call;
    const char* half_call;
    const char* split_call;
    const char* make_v_call;
    const char* k_const_decl;
    bool k_const_32;
    const char* g_table_decl;
    const char* lg_table_decl;
    bool table_32;
    const char* window_tokens[3];
    SdrMultiplier muls[3];
    int mul_count;
};

const SdrBackend kBackends[] = {
    { "CUDA", "src/cuda/include/ct/ct_point.cuh", "src/cuda/include/ct/ct_scalar.cuh",
      "ct_signed_digit_recode", "ct_signed_digit_recode(",
      "scalar_add(", "scalar_half(", "ct_glv_decompose(", "ct_glv_make_v(",
      "CT_SD_K_CONST[4]", false, "CT_SD_G_ODD[16][8]", "CT_SD_LAMBDA_G_ODD[16][8]", false,
      { "CT_SD_GROUP_SIZE=5;", "CT_SD_TABLE_SIZE=1<<(CT_SD_GROUP_SIZE-1);", "CT_SD_GROUPS=26;" },
      { { "ct_generator_mul", "" }, { "ct_scalar_mul", "" },
        { "ct_scalar_mul_varbase", "ct_scalar_mul(" } }, 3 },
    { "OpenCL", "src/opencl/kernels/secp256k1_ct_point.cl", "src/opencl/kernels/secp256k1_ct_scalar.cl",
      "ct_signed_digit_recode_impl", "ct_signed_digit_recode_impl(",
      "ct_scalar_add_impl(", "ct_scalar_half_impl(", "ct_glv_decompose_impl(", "ct_glv_make_v_impl(",
      "CT_SD_K_CONST[4]", false, "CT_SD_G_ODD[16][8]", "CT_SD_LAMBDA_G_ODD[16][8]", false,
      { "#defineCT_SD_GROUP_SIZE5", "#defineCT_SD_TABLE_SIZE16", "#defineCT_SD_GROUPS26" },
      { { "ct_generator_mul_impl", "" }, { "ct_scalar_mul_point", "" }, { "", "" } }, 2 },
    { "Metal", "src/metal/shaders/secp256k1_ct_point.h", "src/metal/shaders/secp256k1_ct_scalar.h",
      "ct_signed_digit_recode", "ct_signed_digit_recode(",
      "ct_scalar_add(", "ct_scalar_half(", "ct_glv_decompose(", "ct_glv_make_v(",
      "CT_SD_K_CONST_METAL[8]", true, "CT_SD_G_ODD_METAL[16][16]", "CT_SD_LAMBDA_G_ODD_METAL[16][16]", true,
      { "#defineCT_SD_GROUP_SIZE5", "#defineCT_SD_TABLE_SIZE16", "#defineCT_SD_GROUPS26" },
      { { "ct_generator_mul_metal", "" }, { "ct_scalar_mul_point", "" }, { "", "" } }, 2 },
};

// The old CUDA ct_generator_mul shape (unsigned 4-bit windows over the GLV
// halves of k, identity at table entry 0, accumulator seeded with infinity).
const char* const kOldPattern =
    "    CTGLVDecomposition glv = ct_glv_decompose(k);\n"
    "    CTAffinePoint table_a[16];\n"
    "    field_set_zero(&table_a[0].x);\n"
    "    field_set_zero(&table_a[0].y);\n"
    "    table_a[0].infinity = ~(uint64_t)0;\n"
    "    CTJacobianPoint result;\n"
    "    ct_point_set_infinity(&result);\n"
    "    for (int w = 32; w >= 0; --w) {\n"
    "        ct_point_dbl(&result, &result);\n"
    "        int d1 = (int)((glv.k1.limbs[(w * 4) >> 6] >> ((w * 4) & 63)) & 0xF);\n"
    "        CTAffinePoint entry1;\n"
    "        ct_affine_table_lookup(table_a, 16, d1, &entry1);\n"
    "        ct_point_add_mixed(&result, &entry1, &tmp);\n"
    "    }\n";

std::string sdr_load(const char* rel) {
    return sdr_strip_comments(audit_read_source_file(rel));
}

} // namespace

int test_regression_gpu_ct_signed_digit_recoding_run() {
    g_pass = 0; g_fail = 0;
    std::printf("======================================================================\n");
    std::printf("  Regression: GPU CT signed-digit recoding (DPA hardening, CPU parity)\n");
    std::printf("======================================================================\n\n");

    // CPU reference K_CONST (scalar_mul_jac)
    std::string const cpu_src = sdr_load("src/cpu/src/ct_point.cpp");
    std::vector<std::uint64_t> const cpu_k =
        sdr_initializer_hex(sdr_function_body(cpu_src, "scalar_mul_jac"), "K_CONST");
    CHECK(cpu_k.size() == 4, "SDR-1: CPU scalar_mul_jac K_CONST resolves (4 limbs)");

    std::vector<std::uint64_t> tables_g[3], tables_lg[3];
    std::string bodies_point[3], bodies_scalar[3];
    bool all_resolved = true;

    for (int bi = 0; bi < 3; ++bi) {
        const SdrBackend& be = kBackends[bi];
        std::string const point = sdr_load(be.point_file);
        std::string const scal = sdr_load(be.scalar_file);
        bodies_point[bi] = point;
        bodies_scalar[bi] = scal;
        CHECK(!point.empty(), std::string("SDR-1: ") + be.point_file + " resolves");
        CHECK(!scal.empty(), std::string("SDR-1: ") + be.scalar_file + " resolves");
        if (point.empty() || scal.empty()) { all_resolved = false; continue; }
        std::printf("  [%s]\n", be.label);

        // SDR-2: every multiplier
        for (int mi = 0; mi < be.mul_count; ++mi) {
            const SdrMultiplier& m = be.muls[mi];
            std::vector<std::string> const probs = sdr_multiplier_problems(
                sdr_function_body(point, m.name), be.recode_call, m.delegate_call);
            for (auto const& pr : probs) std::printf("    %s: %s\n", m.name, pr.c_str());
            CHECK(probs.empty(), std::string("SDR-2: ") + be.label + " " + m.name
                  + " -- no infinity-seeded accumulator, no identity entry, signed-digit recoding");
        }
        // Variable-base multipliers keep the fail-closed P = infinity output.
        std::string const vb = sdr_squash(sdr_function_body(point, be.label[0] == 'C'
                                                                      ? "ct_scalar_mul"
                                                                      : "ct_scalar_mul_point"));
        CHECK(vb.find("infinity|=p_inf") != std::string::npos
              && vb.find("ct_point_clear_if_infinity(") != std::string::npos,
              std::string("SDR-2: ") + be.label + " variable-base k*P forces infinity for P = infinity");
        // The signed lookups negate in CT and never return the identity.
        const char* const lookups[] = { "ct_sd_table_lookup", "ct_sd_const_table_lookup" };
        for (const char* lk : lookups) {
            std::string const lb = sdr_squash(sdr_function_body(point, lk));
            CHECK(lb.find("ct_sd_digit(") != std::string::npos
                  && lb.find("ct_point_cneg_y(") != std::string::npos
                  && lb.find("infinity=0;") != std::string::npos
                  && lb.find("infinity=~") == std::string::npos,
                  std::string("SDR-2: ") + be.label + " " + lk + " -- odd entry, CT y-negation, never identity");
        }

        // SDR-3: recoding, K_CONST, window constants
        std::string const rb = sdr_squash(sdr_function_body(scal, be.recode_fn));
        CHECK(rb.find(sdr_squash(be.k_const_decl).substr(0, std::string(be.k_const_decl).find('[')))
                  != std::string::npos
              && rb.find(be.add_call) != std::string::npos
              && rb.find(be.half_call) != std::string::npos
              && rb.find(be.split_call) != std::string::npos
              && sdr_count(rb, be.make_v_call) == 2,
              std::string("SDR-3: ") + be.label + " " + be.recode_fn
                  + " adds K_CONST, halves, splits s with CT GLV and offsets both halves");
        std::vector<std::uint64_t> k = sdr_initializer_hex(scal, be.k_const_decl);
        if (be.k_const_32) k = sdr_join32(k);
        CHECK(k.size() == 4 && k == cpu_k,
              std::string("SDR-3: ") + be.label + " K_CONST equals the CPU scalar_mul_jac K_CONST");
        std::string const sq = sdr_squash(scal);
        CHECK(sq.find(be.window_tokens[0]) != std::string::npos
              && sq.find(be.window_tokens[1]) != std::string::npos
              && sq.find(be.window_tokens[2]) != std::string::npos,
              std::string("SDR-3: ") + be.label + " uses the CPU window: 5-bit groups, 16 odd multiples, 26 groups");

        // SDR-5 inputs
        tables_g[bi] = sdr_initializer_hex(point, be.g_table_decl);
        tables_lg[bi] = sdr_initializer_hex(point, be.lg_table_decl);
        if (be.table_32) {
            tables_g[bi] = sdr_join32(tables_g[bi]);
            tables_lg[bi] = sdr_join32(tables_lg[bi]);
        }
        CHECK(point.find("G_TABLE_A") == std::string::npos && point.find("G_TABLE_B") == std::string::npos,
              std::string("SDR-5: ") + be.label + " identity-padded G_TABLE_A / G_TABLE_B tables are gone");
    }

    // SDR-4: halving keeps the carry of a + n (OpenCL, Metal)
    std::string const ocl_half = sdr_squash(sdr_function_body(bodies_scalar[1], "ct_scalar_half_impl"));
    std::string const mtl_half = sdr_squash(sdr_function_body(bodies_scalar[2], "ct_scalar_half"));
    CHECK(ocl_half.find("(carry&odd_mask)<<63") != std::string::npos,
          "SDR-4: OpenCL ct_scalar_half_impl shifts the carry of a + n into bit 255");
    CHECK(mtl_half.find("(carry&odd_mask)<<31") != std::string::npos,
          "SDR-4: Metal ct_scalar_half shifts the carry of a + n into bit 255");

    // SDR-5: constant tables
    if (all_resolved) {
        for (int bi = 0; bi < 3; ++bi) {
            std::vector<std::string> const probs = sdr_table_problems(tables_g[bi], tables_lg[bi]);
            for (auto const& pr : probs) std::printf("    %s tables: %s\n", kBackends[bi].label, pr.c_str());
            CHECK(probs.empty(), std::string("SDR-5: ") + kBackends[bi].label
                  + " odd-multiple tables: start at G, on the curve, no zero coordinate, lambda = (beta*x, y)");
        }
        CHECK(tables_g[0] == tables_g[1] && tables_g[0] == tables_g[2]
              && tables_lg[0] == tables_lg[1] && tables_lg[0] == tables_lg[2],
              "SDR-5: CUDA, OpenCL and Metal odd-multiple tables are identical");
    }
    std::string const mtl_test = audit_read_source_file("src/metal/tests/metal_extended_test.mm");
    CHECK(!mtl_test.empty() && mtl_test.find("CT_G_TABLE_A_METAL") == std::string::npos,
          "SDR-5: src/metal/tests/metal_extended_test.mm no longer reads CT_G_TABLE_A_METAL");

    // SDR-6: negative controls
    {
        std::vector<std::string> const old_probs =
            sdr_multiplier_problems(kOldPattern, "ct_signed_digit_recode(", "");
        bool seeded = false, identity = false, recode = false;
        for (auto const& pr : old_probs) {
            if (pr.find("seeded") != std::string::npos) seeded = true;
            if (pr.find("identity") != std::string::npos) identity = true;
            if (pr.find("K_CONST") != std::string::npos) recode = true;
        }
        CHECK(seeded && identity && recode,
              "SDR-6: the scan rejects the old pattern (infinity seed, identity entry, no recoding)");

        if (all_resolved) {
            std::string const real = sdr_function_body(bodies_point[0], "ct_generator_mul");
            CHECK(sdr_multiplier_problems(real, "ct_signed_digit_recode(", "").empty()
                  && !sdr_multiplier_problems(real + "\n    ct_point_set_infinity(&acc);\n",
                                              "ct_signed_digit_recode(", "").empty(),
                  "SDR-6: an infinity seed inserted into the real CUDA ct_generator_mul is rejected");

            std::string ocl = sdr_function_body(bodies_point[1], "ct_generator_mul_impl");
            std::size_t const at = ocl.find("ct_signed_digit_recode_impl(");
            bool removed_rejected = false;
            if (at != std::string::npos) {
                ocl.replace(at, std::string("ct_signed_digit_recode_impl(").size(), "ct_glv_decompose_impl(");
                removed_rejected = !sdr_multiplier_problems(ocl, "ct_signed_digit_recode_impl(", "").empty();
            }
            CHECK(removed_rejected,
                  "SDR-6: the real OpenCL ct_generator_mul_impl without the recoding call is rejected");

            std::string const mtl_gen = sdr_function_body(bodies_point[2], "ct_generator_mul_metal");
            CHECK(!sdr_multiplier_problems(mtl_gen + "\n CTJacobianPoint r = ct_point_infinity();\n",
                                           "ct_signed_digit_recode(", "").empty(),
                  "SDR-6: an infinity seed inserted into the real Metal ct_generator_mul_metal is rejected");

            std::vector<std::uint64_t> bad = tables_g[2];
            if (bad.size() == 128) bad[8 * 5 + 2] ^= 0x10;
            CHECK(bad != tables_g[0] && !sdr_table_problems(bad, tables_lg[2]).empty(),
                  "SDR-6: a table with one flipped limb fails the cross-backend and on-curve checks");

            std::vector<std::uint64_t> zero = tables_g[1];
            if (zero.size() == 128) { for (int j = 0; j < 4; ++j) zero[8 * 3 + j] = 0; }
            CHECK(!sdr_table_problems(zero, tables_lg[1]).empty(),
                  "SDR-6: a table entry with a zero x coordinate is rejected");
        }
        std::string const old_half = sdr_squash(
            "    r->limbs[3] = src[3] >> 1;\n");
        CHECK(old_half.find("(carry&odd_mask)<<63") == std::string::npos,
              "SDR-6: the halving check rejects a halving that drops the carry");
    }

    std::printf("\n[regression_gpu_ct_signed_digit_recoding] %d/%d checks passed\n",
                g_pass, g_pass + g_fail);
    return (g_fail > 0) ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() {
    return test_regression_gpu_ct_signed_digit_recoding_run();
}
#endif
