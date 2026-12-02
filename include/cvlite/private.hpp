// Internal helpers shared by cvlite sources. Not part of the public API.
#pragma once
#include <cmath>
#include <type_traits>

// ---------------------------------------------------------------------------------
// Floating-point contraction model.
//
// OpenCV's vectorised code paths use v_fma()/v_muladd(), which compile to fused
// multiply-add instructions on AArch64 NEON and on x86 AVX2/AVX-512 dispatch
// targets, but to separate mul+add on SSE-only x86 and ARMv7.  To reproduce
// OpenCV bit-for-bit, cvlite performs those particular operations with std::fma
// when CVLITE_FMA=1 and with an explicit (non-contracted) mul+add otherwise.
// All other arithmetic is written in the same order as OpenCV and the library is
// compiled with -ffp-contract=off so that the compiler never fuses on its own.
//
//   CVLITE_FMA=1 : AArch64, x86-64 with AVX2 (the default on any CPU from ~2013+)
//   CVLITE_FMA=0 : x86 without AVX2 (OpenCV falls back to SSE2/SSE3), ARMv7
// ---------------------------------------------------------------------------------
#ifndef CVLITE_FMA
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || defined(_M_X64)
#define CVLITE_FMA 1
#else
#define CVLITE_FMA 0
#endif
#endif

// Number of float32 lanes of the SIMD target OpenCV dispatches to (AVX2: 8, NEON/SSE: 4).
#ifndef CVLITE_SIMD_LANES_F32
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || !CVLITE_FMA
#define CVLITE_SIMD_LANES_F32 4
#else
#define CVLITE_SIMD_LANES_F32 8
#endif
#endif

namespace CVLITE_NAMESPACE {
namespace detail {

constexpr int kSimdLanesF32 = CVLITE_SIMD_LANES_F32;
constexpr int kSimdLanesF64 = CVLITE_SIMD_LANES_F32 / 2;
constexpr bool kFma = CVLITE_FMA != 0;

// v_fma(a, b, c) = a*b + c as executed by OpenCV's universal intrinsics.
inline float simd_fma(float a, float b, float c) {
#if CVLITE_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;  // never contracted: cvlite is built with -ffp-contract=off
#endif
}
inline double simd_fma(double a, double b, double c) {
#if CVLITE_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// The scalar tail `src*a + b` of an OpenCV SIMD loop (same type promotion rules).
template <typename S, typename W>
inline auto scalar_madd(S s, W a, W b) -> decltype(s * a + b) {
    typedef decltype(s * a + b) R;
    return simd_fma((R)s, (R)a, (R)b);
}

// Plain (never fused) helpers for code that must not use FMA.
inline float mul_add_nofma(float a, float b, float c) {
    return a * b + c;  // never contracted: cvlite is built with -ffp-contract=off
}
inline double mul_add_nofma(double a, double b, double c) {
    return a * b + c;
}

}  // namespace detail
}  // namespace CVLITE_NAMESPACE
