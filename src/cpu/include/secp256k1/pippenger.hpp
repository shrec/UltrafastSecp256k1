#ifndef SECP256K1_PIPPENGER_HPP
#define SECP256K1_PIPPENGER_HPP
#pragma once

// ============================================================================
// Pippenger Bucket Method for Multi-Scalar Multiplication
// ============================================================================
//
// Computes: R = s_1*P_1 + s_2*P_2 + ... + s_n*P_n
//
// Algorithm (bucket method, a.k.a. Pippenger):
//   1. Choose window width c from an empirically tuned CPU heuristic.
//   2. Represent each scalar s in base-2^c digits.
//   3. For each digit position j (from MSB to LSB):
//      a. Scatter: place P into bucket[digit_j(s)] for all i.
//      b. Aggregate: sum buckets as Sum = Sum_{b=1}^{2^c-1} b * bucket[b].
//         Computed bottom-up: running_sum += bucket[b], partial_sum += running_sum.
//      c. Combine: R = R*2^c + Sum
//
// Complexity: O(n/c + 2^c + 256*dbl) vs Strauss O(256 + n*2^(w-1))
// Current CPU crossover: Pippenger wins around n ~= 48.
//
// This implementation:
//   - Pre-allocates all buckets in a single flat array (no heap per iteration)
//   - Uses predecoded digits and bucket reuse on the optimized CPU path
//   - Falls back to Strauss for small n
//
// Reference: Bernstein, Doumen, Lange, Oosterwijk (2012),
//            "Faster batch forgery identification"
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>
#include "secp256k1/scalar.hpp"
#include "secp256k1/point.hpp"

namespace secp256k1 {

// -- Pippenger Multi-Scalar Multiplication ------------------------------------
// Computes: R = sum( scalars[i] * points[i] ) for i in [0, n).
// Uses bucket method (Pippenger) which is asymptotically optimal.
//
// Parameters:
//   scalars  - array of n scalars
//   points   - array of n points
//   n        - number of scalar-point pairs
//
// Performance: O(n/c + 2^c) per window, with c chosen from measured bands.
//   n=256:   ~4x faster than Strauss
//   n=1024:  ~8x faster than Strauss
//   n=4096:  ~12x faster than Strauss

fast::Point pippenger_msm(const fast::Scalar* scalars,
                          const fast::Point* points,
                          std::size_t n);

// Convenience: vector version
fast::Point pippenger_msm(const std::vector<fast::Scalar>& scalars,
                          const std::vector<fast::Point>& points);

// -- Optimal Window Width -----------------------------------------------------
// Returns the optimal bucket window width c for n points.
// Uses measured CPU bands, not just the textbook floor(log2(n)) heuristic.
unsigned pippenger_optimal_window(std::size_t n);

// -- Unified MSM (auto-selects best algorithm) --------------------------------
// Automatically picks Strauss for very small MSMs and Pippenger from n >= 48.
// GLV variant: decomposes every scalar into two ~128-bit halves and runs the
// same bucket engine over 2n points with half the windows. Same result as
// pippenger_msm, different cost profile -- see the note in pippenger.cpp.
fast::Point pippenger_msm_glv(const fast::Scalar* scalars,
                              const fast::Point* points,
                              std::size_t n);

// Short-scalar GLV variant, the Schnorr batch-verification shape. Computes
//   sum_i full_scalars[i]  * full_points[i]   (i < n_full)
// + sum_j short_scalars[j] * short_points[j]  (j < n_short)
// The full-width stream is GLV-split as in pippenger_msm_glv; the short stream
// is expected to be below 2^128 and enters the bucket engine unsplit, so the
// MSM runs over 2*n_full + n_short points with 129-bit scalars. A short scalar
// that is NOT below 2^128 is detected and GLV-split instead (never truncated),
// so the result is exact for any input. Variable-time: public data only.
fast::Point pippenger_msm_glv_short(const fast::Scalar* full_scalars,
                                    const fast::Point* full_points,
                                    std::size_t n_full,
                                    const fast::Scalar* short_scalars,
                                    const fast::Point* short_points,
                                    std::size_t n_short);

// -- Bucket accumulation mode -------------------------------------------------
// How the bucket phase of the Pippenger engine sums the points of one bucket.
//
//   kJacobian  every point is added into a Jacobian bucket (mixed additions).
//   kAffine    the buckets stay affine: each round pairs the pending points of
//              every bucket, inverts all the pairs' denominators with ONE
//              batched (Montgomery-trick) inversion and applies affine
//              additions. Exceptional pairs are handled exactly: the same point
//              twice is a doubling, P and -P cancel to the point at infinity. A
//              zero batch product (unreachable for curve points) drops the
//              whole MSM back to kJacobian.
//
// Both modes return the same group element for every input; only the speed
// differs. kAffine is used only for the signed-digit windows (c >= 7) with
// all-affine input points; any other call runs kJacobian whatever is asked.
// The 52-bit field build is required for kAffine; without it every call runs
// kJacobian. Variable-time: public data only.
enum class PippengerBuckets : int {
    kJacobian = 0,
    kAffine = 1,
};

// pippenger_msm_glv_short with an explicit bucket mode. The six-argument form
// above is kJacobian; callers opt in to kAffine where it measured faster.
fast::Point pippenger_msm_glv_short(const fast::Scalar* full_scalars,
                                    const fast::Point* full_points,
                                    std::size_t n_full,
                                    const fast::Scalar* short_scalars,
                                    const fast::Point* short_points,
                                    std::size_t n_short,
                                    PippengerBuckets buckets);

namespace detail {
// Test view of the bucket engine itself: sum scalars[i] * points[i] with the
// window width `c` and the scalar bit bound `scalar_bits` forced (every scalar
// must be below 2^scalar_bits), in the given bucket mode. Lets the audit drive
// every window band and compare the two modes on identical input. Not for
// production use.
fast::Point pippenger_core_for_test(const fast::Scalar* scalars,
                                    const fast::Point* points,
                                    std::size_t n,
                                    unsigned c,
                                    unsigned scalar_bits,
                                    PippengerBuckets buckets);
} // namespace detail

fast::Point msm(const fast::Scalar* scalars,
                const fast::Point* points,
                std::size_t n);

fast::Point msm(const std::vector<fast::Scalar>& scalars,
                const std::vector<fast::Point>& points);

} // namespace secp256k1

#endif // SECP256K1_PIPPENGER_HPP
