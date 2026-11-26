#pragma once

// Batch APIs require disjoint input/output/workspace buffers. Keep these
// extensions localized; unsupported compilers still get correct plain loops.
#if defined(__clang__)
#define MATHLIB_DG_RESTRICT __restrict__
#define MATHLIB_DG_IVDEP _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__)
#define MATHLIB_DG_RESTRICT __restrict__
#define MATHLIB_DG_IVDEP _Pragma("GCC ivdep")
#elif defined(_MSC_VER)
#define MATHLIB_DG_RESTRICT __restrict
#define MATHLIB_DG_IVDEP __pragma(loop(ivdep))
#else
#define MATHLIB_DG_RESTRICT
#define MATHLIB_DG_IVDEP
#endif
