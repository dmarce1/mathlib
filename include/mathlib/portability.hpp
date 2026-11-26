#pragma once

// Host-only consumers do not need CUDA headers or a CUDA runtime.
#ifndef MATHLIB_HD
#if defined(__CUDACC__)
#define MATHLIB_HD __host__ __device__
#else
#define MATHLIB_HD
#endif
#endif
