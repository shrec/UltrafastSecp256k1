// ============================================================================
// test_lanes_field_differential.cpp -- lane-parallel field arithmetic and its
//                                      CPU-feature dispatch, against the
//                                      scalar field
// ============================================================================
//
// The lane verifiers (ecdsa/schnorr/bch_schnorr_verify_lanes, and the batch
// APIs when a lane backend is chosen) are built on lane-parallel field
// arithmetic: Ifma512x8 (zmm, radix 2^52, vpmadd52luq/huq), Ifma256x4 (ymm,
// EVEX), AvxIfma256x4 (ymm, VEX AVX-IFMA) and Avx2x4 (radix 2^26 x 10 limbs,
// vpmuludq). Which one runs is decided from one cached, maskable x86-64
// feature view (secp256k1/cpu_features.hpp): AVX / AVX-512 count only when
// XCR0 shows the OS saves that state, and UFSECP_CPU_DISABLE /
// set_cpu_disable_mask() can only turn features off.
//
// A lane op that drops a carry at a 52-bit (or 26-bit) limb boundary, or a
// weak-normal value that leaks out non-canonical, is a wrong field element in
// a signature verifier; a dispatcher that picks a backend from an
// unmasked or OS-disabled feature runs an instruction set the CPU (or OS)
// does not provide. Both were covered only by unit tests outside CAAS.
//
//   LF-1  CPU feature decode over a synthetic CPUID / XGETBV source: AVX2 and
//         AVX-512F/VL/IFMA are reported only when XCR0 enables the matching
//         register state; the mask turns features off and never on
//   LF-2  dispatch helpers: lane_backend_supported follows the decoded view
//         (and the masked view), default_lane_backend prefers
//         Ifma512x8 > AvxIfma256x4 > Avx2x4 > None, resolve_lane_selection
//         (UFSECP_LANES) never returns a backend outside the available mask
//         and reports why; lane_field_kernels(b) is non-null exactly for the
//         available backends; the process selection equals the pure resolve
//   LF-3  every lane backend compiled in AND supported here, forced through
//         lane_field_kernels(b): load/store, normalize, add, sub, mul, sqr,
//         negate, mul_small, inverse, is_zero, equal, select and a mixed op
//         chain equal fast::FieldElement (canonical outputs) on edge elements
//         (0, 1, 2, p-1, p-2, p and p+1 raw, 2^255, 2^256-1, 2^k - 1 / 2^k /
//         2^k + 1 at every 26- and 52-bit limb boundary, the top-limb maxima)
//         in every pairing, plus seeded random and random non-canonical
//         [p, 2^256) inputs; the kernels' limb-bound counter stays 0
//
// Hosts without a lane backend still run LF-1 / LF-2 (pure functions); LF-3
// prints which backends it ran and which this CPU lacks.
// ============================================================================

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "secp256k1/cpu_features.hpp"
#include "secp256k1/field.hpp"
#include "secp256k1/lanes.hpp"

#include "audit_check.hpp"

static int g_pass = 0, g_fail = 0;

namespace {

using secp256k1::fast::FieldElement;
namespace lanes = secp256k1::lanes;
using lanes::LaneBackend;
using lanes::LaneFieldKernels;
using W4 = std::array<std::uint64_t, 4>;

constexpr W4 kP = {{ 0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL,
                     0xFFFFFFFFFFFFFFFFULL }};

const LaneBackend kAllBackends[] = { LaneBackend::Avx2x4, LaneBackend::AvxIfma256x4,
                                     LaneBackend::Ifma256x4, LaneBackend::Ifma512x8 };

// ---- synthetic CPUID ---------------------------------------------------------
class SyntheticCpuid : public secp256k1::CpuidSource {
public:
    std::uint32_t leaf7_ebx = 0;
    std::uint32_t leaf7_1_eax = 0;
    std::uint64_t xcr0 = 0;
    secp256k1::CpuidRegs cpuid(std::uint32_t leaf, std::uint32_t subleaf) const override {
        secp256k1::CpuidRegs r;
        if (leaf == 0) {                          // max leaf 7, "GenuineIntel"
            r.eax = 7; r.ebx = 0x756E6547u; r.edx = 0x49656E69u; r.ecx = 0x6C65746Eu;
        } else if (leaf == 1) {
            r.eax = 0x000906A3u;                  // family 6
            r.ecx = (1u << 27) | (1u << 28);      // OSXSAVE, AVX
        } else if (leaf == 7 && subleaf == 0) {
            r.eax = 1;
            r.ebx = leaf7_ebx;
        } else if (leaf == 7 && subleaf == 1) {
            r.eax = leaf7_1_eax;
        } else if (leaf == 0x80000000u) {
            r.eax = 0x80000000u;
        }
        return r;
    }
    std::uint64_t xgetbv(std::uint32_t index) const override { return index == 0 ? xcr0 : 0; }
};

constexpr std::uint32_t kL7Avx2 = 1u << 5, kL7Bmi2 = 1u << 8, kL7Avx512F = 1u << 16,
                        kL7Ifma = 1u << 21, kL7Avx512VL = 1u << 31;
constexpr std::uint32_t kL71AvxIfma = 1u << 23;

// ---- field helpers ---------------------------------------------------------
W4 lf_canon(const FieldElement& f) {
    auto const b = f.to_bytes();
    W4 r{};
    for (int i = 0; i < 4; ++i) {
        std::uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v = (v << 8) | b[static_cast<std::size_t>(8 * (3 - i) + j)];
        r[static_cast<std::size_t>(i)] = v;
    }
    return r;
}

FieldElement lf_fe(const W4& w) { return FieldElement::from_limbs({ w[0], w[1], w[2], w[3] }); }

W4 lf_add_raw(const W4& a, const W4& b, bool* carry_out = nullptr) {
    W4 r{};
    std::uint64_t c = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        std::uint64_t const s = a[i] + c;
        std::uint64_t const c1 = s < c ? 1u : 0u;
        r[i] = s + b[i];
        c = c1 + (r[i] < s ? 1u : 0u);
    }
    if (carry_out) *carry_out = c != 0;
    return r;
}

W4 lf_sub_small(const W4& a, std::uint64_t s) {
    W4 r = a;
    for (std::size_t i = 0; i < 4; ++i) {
        std::uint64_t const before = r[i];
        r[i] = before - s;
        if (before >= s) break;
        s = 1;
    }
    return r;
}

W4 lf_pow2(unsigned bit) {
    W4 r{};
    if (bit < 256) r[bit / 64] = std::uint64_t{1} << (bit % 64);
    return r;
}

std::vector<W4> lf_edges() {
    std::vector<W4> v;
    v.push_back(W4{});
    v.push_back({{ 1, 0, 0, 0 }});
    v.push_back({{ 2, 0, 0, 0 }});
    v.push_back(lf_sub_small(kP, 1));                 // p - 1
    v.push_back(lf_sub_small(kP, 2));                 // p - 2
    v.push_back(kP);                                  // p (raw; == 0)
    v.push_back(lf_add_raw(kP, {{ 1, 0, 0, 0 }}));    // p + 1 (raw; == 1)
    v.push_back(lf_pow2(255));
    v.push_back({{ ~0ULL, ~0ULL, ~0ULL, ~0ULL }});    // 2^256 - 1 (raw)
    v.push_back({{ 0x1000003D1ULL, 0, 0, 0 }});       // 2^256 mod p
    for (unsigned k = 26; k < 256; k += 26) {         // every 26- and 52-bit limb boundary
        W4 const b = lf_pow2(k);
        v.push_back(lf_sub_small(b, 1));
        v.push_back(b);
        v.push_back(lf_add_raw(b, {{ 1, 0, 0, 0 }}));
    }
    v.push_back({{ 0, 0, 0, 0xFFFF000000000000ULL }});   // 2^256 - 2^208 (radix-52 top limb max)
    v.push_back({{ 0, 0, 0, 0xFFFFFC0000000000ULL }});   // 2^256 - 2^234 (radix-26 top limb max)
    v.push_back(lf_sub_small(kP, 0x1000003D1ULL));
    return v;
}

std::uint64_t lf_rng_state = 0xC0FFEE1234567ULL;
std::uint64_t lf_rng() {
    lf_rng_state ^= lf_rng_state << 13;
    lf_rng_state ^= lf_rng_state >> 7;
    lf_rng_state ^= lf_rng_state << 17;
    return lf_rng_state;
}

struct LfInputs {
    std::vector<std::uint64_t> a, b;
    std::size_t n = 0;
};

LfInputs lf_inputs() {
    std::vector<W4> const e = lf_edges();
    LfInputs in;
    auto push = [&](const W4& x, const W4& y) {
        in.a.insert(in.a.end(), x.begin(), x.end());
        in.b.insert(in.b.end(), y.begin(), y.end());
        ++in.n;
    };
    for (const W4& x : e)
        for (const W4& y : e) push(x, y);
    for (int i = 0; i < 2048; ++i) {
        W4 x = {{ lf_rng(), lf_rng(), lf_rng(), lf_rng() }};
        W4 y = {{ lf_rng(), lf_rng(), lf_rng(), lf_rng() }};
        push(x, y);
    }
    for (int i = 0; i < 256; ++i) {                   // non-canonical [p, 2^256)
        W4 x = kP;
        x[0] += lf_rng() % 0x1000003D0ULL;
        push(x, e[static_cast<std::size_t>(i) % e.size()]);
    }
    in.n = in.a.size() / 4;
    return in;
}

// Counts mismatches of r against expected values.
int lf_compare(const char* backend, const char* op, const std::vector<std::uint64_t>& r,
               const std::vector<W4>& e, const LfInputs& in) {
    int bad = 0;
    for (std::size_t i = 0; i < e.size(); ++i) {
        W4 got;
        std::memcpy(got.data(), &r[4 * i], 32);
        if (got != e[i]) {
            if (bad < 3)
                std::printf("    [%s] %s mismatch at %zu: a=%016llx%016llx%016llx%016llx\n", backend, op, i,
                            (unsigned long long)in.a[4 * i + 3], (unsigned long long)in.a[4 * i + 2],
                            (unsigned long long)in.a[4 * i + 1], (unsigned long long)in.a[4 * i]);
            ++bad;
        }
    }
    return bad;
}

FieldElement lf_chain_ref(FieldElement x, FieldElement y, const std::vector<std::uint8_t>& ops) {
    FieldElement const three = FieldElement::from_uint64(3);
    for (std::uint8_t op : ops) {
        switch (op) {
        case 0: x = x + y; break;
        case 1: x = x - y; break;
        case 2: x = x * y; break;
        case 3: x = x.square(); break;
        case 4: x = FieldElement::zero() - x; break;
        case 5: x = x * three; break;
        case 6: y = y + x; break;
        default: y = x * y; break;
        }
    }
    return x;
}

void lf_backend(const LaneFieldKernels& k, const LfInputs& in) {
    const char* const name = lanes::lane_backend_name(k.backend);
    std::size_t const n = in.n;
    std::printf("  [%s] %u lanes, radix 2^%u x %u limbs, %zu elements\n", name, k.lanes, k.limb_bits,
                k.limb_count, n);
    std::vector<FieldElement> fa(n), fb(n);
    for (std::size_t i = 0; i < n; ++i) {
        W4 a, b;
        std::memcpy(a.data(), &in.a[4 * i], 32);
        std::memcpy(b.data(), &in.b[4 * i], 32);
        fa[i] = lf_fe(a);
        fb[i] = lf_fe(b);
    }
    std::uint64_t const viol0 = k.bound_violations();
    std::vector<std::uint64_t> r(4 * n);
    std::vector<W4> e(n);
    auto run1 = [&](const char* op, LaneFieldKernels::Fn1 fn, auto&& ref) {
        fn(r.data(), in.a.data(), n);
        for (std::size_t i = 0; i < n; ++i) e[i] = lf_canon(ref(i));
        CHECK(lf_compare(name, op, r, e, in) == 0, std::string("LF-3: [") + name + "] " + op + " == FieldElement");
    };
    auto run2 = [&](const char* op, LaneFieldKernels::Fn2 fn, auto&& ref) {
        fn(r.data(), in.a.data(), in.b.data(), n);
        for (std::size_t i = 0; i < n; ++i) e[i] = lf_canon(ref(i));
        CHECK(lf_compare(name, op, r, e, in) == 0, std::string("LF-3: [") + name + "] " + op + " == FieldElement");
    };
    FieldElement const zero = FieldElement::zero();
    run1("load/store", k.load_store, [&](std::size_t i) { return fa[i]; });
    run1("normalize", k.normalize, [&](std::size_t i) { return fa[i]; });
    run2("add", k.add, [&](std::size_t i) { return fa[i] + fb[i]; });
    run2("sub", k.sub, [&](std::size_t i) { return fa[i] - fb[i]; });
    run2("mul", k.mul, [&](std::size_t i) { return fa[i] * fb[i]; });
    run1("sqr", k.sqr, [&](std::size_t i) { return fa[i].square(); });
    run1("negate", k.negate, [&](std::size_t i) { return zero - fa[i]; });
    run1("inverse", k.inverse, [&](std::size_t i) { return fa[i] == zero ? zero : fa[i].inverse(); });
    for (std::uint32_t c : { 0u, 1u, 3u, 977u, 0x10000u, 0xFFFFFFFFu }) {
        k.mul_small(r.data(), in.a.data(), c, n);
        FieldElement const fc = FieldElement::from_uint64(c);
        for (std::size_t i = 0; i < n; ++i) e[i] = lf_canon(fa[i] * fc);
        CHECK(lf_compare(name, "mul_small", r, e, in) == 0,
              std::string("LF-3: [") + name + "] mul_small(" + std::to_string(c) + ") == FieldElement");
    }
    {
        std::vector<std::uint8_t> rb(n), eb(n);
        k.is_zero(rb.data(), in.a.data(), n);
        int bad = 0, zeros = 0;
        for (std::size_t i = 0; i < n; ++i) {
            eb[i] = fa[i] == zero ? 1 : 0;
            zeros += eb[i];
            if ((rb[i] != 0) != (eb[i] != 0)) ++bad;
        }
        CHECK(bad == 0 && zeros >= 2, std::string("LF-3: [") + name + "] is_zero == FieldElement (0 and p both zero)");
        std::vector<std::uint64_t> eqb = in.b;
        for (std::size_t i = 0; i < n; i += 3) std::memcpy(&eqb[4 * i], &in.a[4 * i], 32);
        k.equal(rb.data(), in.a.data(), eqb.data(), n);
        bad = 0;
        int eq = 0;
        for (std::size_t i = 0; i < n; ++i) {
            W4 bb;
            std::memcpy(bb.data(), &eqb[4 * i], 32);
            bool const want = fa[i] == lf_fe(bb);
            eq += want ? 1 : 0;
            if ((rb[i] != 0) != want) ++bad;
        }
        CHECK(bad == 0 && eq > static_cast<int>(n / 4), std::string("LF-3: [") + name + "] equal == FieldElement");
        std::vector<std::uint8_t> mask(n);
        for (auto& m : mask) m = static_cast<std::uint8_t>(lf_rng() & 1u);
        k.select(r.data(), mask.data(), in.a.data(), in.b.data(), n);
        for (std::size_t i = 0; i < n; ++i) e[i] = lf_canon(mask[i] ? fa[i] : fb[i]);
        CHECK(lf_compare(name, "select", r, e, in) == 0, std::string("LF-3: [") + name + "] select == FieldElement");
    }
    {
        std::size_t const cn = n < 37 ? n : 37;          // a partial last vector
        std::vector<std::uint8_t> ops(2000);
        for (auto& op : ops) op = static_cast<std::uint8_t>(lf_rng() & 7u);
        std::vector<std::uint64_t> cr(4 * cn);
        k.chain(cr.data(), in.a.data(), in.b.data(), ops.data(), ops.size(), cn);
        std::vector<W4> ce(cn);
        for (std::size_t i = 0; i < cn; ++i) ce[i] = lf_canon(lf_chain_ref(fa[i], fb[i], ops));
        CHECK(lf_compare(name, "chain", cr, ce, in) == 0,
              std::string("LF-3: [") + name + "] 2000-step mixed op chain == FieldElement");
    }
    CHECK(k.bound_violations() == viol0,
          std::string("LF-3: [") + name + "] limb-bound invariant counter unchanged ("
          + std::to_string(static_cast<unsigned long long>(k.bound_violations() - viol0)) + " new violations)");
}

} // namespace

int test_lanes_field_differential_run() {
    g_pass = 0; g_fail = 0;
    std::printf("======================================================================\n");
    std::printf("  Lane-parallel field arithmetic + CPU-feature dispatch vs scalar field\n");
    std::printf("======================================================================\n\n");

    // ---- LF-1: feature decode over a synthetic source -----------------------
    SyntheticCpuid src;
    src.leaf7_ebx = kL7Avx2 | kL7Bmi2 | kL7Avx512F | kL7Ifma | kL7Avx512VL;
    src.leaf7_1_eax = kL71AvxIfma;
    src.xcr0 = 0xE7;                                    // x87, SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM
    secp256k1::CpuFeatures const full = secp256k1::decode_cpu_features(src);
    CHECK(full.avx2 && full.avx512f && full.avx512vl && full.avx512ifma && full.avx_ifma,
          "LF-1: AVX2, AVX-512F/VL/IFMA and AVX-IFMA reported when CPUID and XCR0 both enable them");
    src.xcr0 = 0x07;                                    // AVX state only
    secp256k1::CpuFeatures const avx_only = secp256k1::decode_cpu_features(src);
    CHECK(avx_only.avx2 && !avx_only.avx512f && !avx_only.avx512vl && !avx_only.avx512ifma,
          "LF-1: XCR0 without the AVX-512 state: AVX-512 flags off, AVX2 on");
    src.xcr0 = 0x03;                                    // no AVX state
    secp256k1::CpuFeatures const no_os = secp256k1::decode_cpu_features(src);
    CHECK(!no_os.avx2 && !no_os.avx512f && !no_os.avx_ifma,
          "LF-1: XCR0 without the AVX state: AVX2 / AVX-512 / AVX-IFMA all off");
    {
        secp256k1::CpuFeatures const m = secp256k1::apply_cpu_disable_mask(full, secp256k1::cpu_mask::kAvx512);
        CHECK(m.avx2 && !m.avx512f && !m.avx512ifma, "LF-1: mask avx512 turns AVX-512 off, keeps AVX2");
        secp256k1::CpuFeatures const m2 = secp256k1::apply_cpu_disable_mask(no_os, secp256k1::cpu_mask::kAll);
        secp256k1::CpuFeatures const m3 = secp256k1::apply_cpu_disable_mask(no_os, 0);
        CHECK(!m2.avx2 && !m3.avx2 && !m3.avx512f, "LF-1: the mask never turns a feature on");
        CHECK(secp256k1::parse_cpu_disable_list("avx2, IFMA ,bogus") ==
                  (secp256k1::cpu_mask::kAvx2 | secp256k1::cpu_mask::kIfma),
              "LF-1: UFSECP_CPU_DISABLE list parse (case-insensitive, blanks, unknown token ignored)");
    }

    // ---- LF-2: dispatch helpers ---------------------------------------------
    CHECK(lanes::lane_backend_supported(LaneBackend::Avx2x4, full)
              && lanes::lane_backend_supported(LaneBackend::Ifma512x8, full)
              && lanes::lane_backend_supported(LaneBackend::Ifma256x4, full)
              && lanes::lane_backend_supported(LaneBackend::AvxIfma256x4, full),
          "LF-2: every lane backend supported on the full synthetic CPU");
    CHECK(lanes::lane_backend_supported(LaneBackend::Avx2x4, avx_only)
              && !lanes::lane_backend_supported(LaneBackend::Ifma512x8, avx_only)
              && !lanes::lane_backend_supported(LaneBackend::Ifma256x4, avx_only),
          "LF-2: AVX-512 OS state off -> no EVEX IFMA backend, AVX2 backend kept");
    {
        bool none = true;
        for (LaneBackend b : kAllBackends) none = none && !lanes::lane_backend_supported(b, no_os);
        CHECK(none && lanes::lane_backend_supported(LaneBackend::None, no_os),
              "LF-2: AVX OS state off -> no lane backend supported (None always is)");
        secp256k1::CpuFeatures const masked =
            secp256k1::apply_cpu_disable_mask(full, secp256k1::cpu_mask::kAvx512 | secp256k1::cpu_mask::kAvxIfma);
        CHECK(!lanes::lane_backend_supported(LaneBackend::Ifma512x8, masked)
                  && !lanes::lane_backend_supported(LaneBackend::AvxIfma256x4, masked)
                  && lanes::lane_backend_supported(LaneBackend::Avx2x4, masked),
              "LF-2: masked view steers support (avx512 + avx_ifma off -> Avx2x4 only)");
    }
    auto bit = [](LaneBackend b) { return lanes::lane_backend_bit(b); };
    unsigned const none_bit = bit(LaneBackend::None);
    CHECK(lanes::default_lane_backend(none_bit) == LaneBackend::None, "LF-2: default pick, nothing available -> None");
    CHECK(lanes::default_lane_backend(none_bit | bit(LaneBackend::Avx2x4)) == LaneBackend::Avx2x4,
          "LF-2: default pick -> Avx2x4");
    CHECK(lanes::default_lane_backend(none_bit | bit(LaneBackend::Avx2x4) | bit(LaneBackend::AvxIfma256x4))
              == LaneBackend::AvxIfma256x4,
          "LF-2: default pick prefers AvxIfma256x4 over Avx2x4");
    CHECK(lanes::default_lane_backend(none_bit | bit(LaneBackend::Avx2x4) | bit(LaneBackend::AvxIfma256x4)
                                      | bit(LaneBackend::Ifma256x4) | bit(LaneBackend::Ifma512x8))
              == LaneBackend::Ifma512x8,
          "LF-2: default pick prefers Ifma512x8 over everything");
    {
        unsigned const avx2_only = none_bit | bit(LaneBackend::Avx2x4);
        lanes::LaneSelection const s0 = lanes::resolve_lane_selection(nullptr, avx2_only);
        CHECK(s0.backend == LaneBackend::Avx2x4 && s0.reason == lanes::LaneSelectionReason::Default,
              "LF-2: UFSECP_LANES unset -> default pick");
        lanes::LaneSelection const s1 = lanes::resolve_lane_selection("ifma512", avx2_only);
        CHECK(s1.backend != LaneBackend::Ifma512x8 && (avx2_only & bit(s1.backend)) != 0
                  && s1.reason == lanes::LaneSelectionReason::Unavailable,
              "LF-2: UFSECP_LANES=ifma512 on an AVX2-only mask is refused (Unavailable), never selected");
        lanes::LaneSelection const s2 = lanes::resolve_lane_selection("off", avx2_only);
        CHECK(s2.backend == LaneBackend::None && s2.reason == lanes::LaneSelectionReason::Forced,
              "LF-2: UFSECP_LANES=off forces the scalar path");
        lanes::LaneSelection const s3 = lanes::resolve_lane_selection("avx2", avx2_only);
        CHECK(s3.backend == LaneBackend::Avx2x4 && s3.reason == lanes::LaneSelectionReason::Forced,
              "LF-2: UFSECP_LANES=avx2 forces Avx2x4 when available");
        lanes::LaneSelection const s4 = lanes::resolve_lane_selection("no_such_isa", avx2_only);
        CHECK((avx2_only & bit(s4.backend)) != 0 && s4.reason == lanes::LaneSelectionReason::UnknownToken,
              "LF-2: unknown UFSECP_LANES token reported, selection stays inside the mask");
    }
    unsigned const avail = lanes::available_lane_backends();
    unsigned const compiled = lanes::compiled_lane_backends();
    CHECK((avail & none_bit) != 0 && (avail & ~compiled) == 0,
          "LF-2: available backends are a subset of the compiled ones (None always available)");
    for (LaneBackend b : kAllBackends) {
        bool const is_avail = (avail & bit(b)) != 0;
        bool const supported = lanes::lane_backend_supported(b, secp256k1::cpu_features());
        bool const is_compiled = (compiled & bit(b)) != 0;
        CHECK(is_avail == (supported && is_compiled),
              std::string("LF-2: ") + lanes::lane_backend_name(b) + " available == compiled && supported by the masked view");
        CHECK((lanes::lane_field_kernels(b) != nullptr) == is_avail,
              std::string("LF-2: lane_field_kernels(") + lanes::lane_backend_name(b) + ") non-null exactly when available");
    }
    {
        lanes::LaneSelection const expect = lanes::resolve_lane_selection(std::getenv("UFSECP_LANES"), avail);
        CHECK(lanes::selected_lane_backend() == expect.backend && (avail & bit(lanes::selected_lane_backend())) != 0,
              "LF-2: the process selection equals resolve_lane_selection(UFSECP_LANES, available) and is available");
    }

    // ---- LF-3: every available backend vs FieldElement -----------------------
    LfInputs const in = lf_inputs();
    int ran = 0;
    for (LaneBackend b : kAllBackends) {
        const LaneFieldKernels* k = lanes::lane_field_kernels(b);
        if (k == nullptr) {
            std::printf("  [%s] not %s on this CPU/build -- not run\n", lanes::lane_backend_name(b),
                        (compiled & bit(b)) ? "supported" : "compiled");
            continue;
        }
        CHECK(k->backend == b && k->lanes == lanes::lane_backend_width(b),
              std::string("LF-3: [") + lanes::lane_backend_name(b) + "] kernel table identity / width");
        lf_backend(*k, in);
        ++ran;
    }
    std::printf("\n  lane backends exercised: %d\n", ran);

    std::printf("\n[lanes_field_differential] %d/%d checks passed\n", g_pass, g_pass + g_fail);
    return (g_fail > 0) ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() {
    return test_lanes_field_differential_run();
}
#endif
