#include <mathlib/tensor/core.hpp>

using namespace mathlib;
using namespace mathlib::TensorIndices;
using Input = Tensor<double, 4, 4>;

#if defined(BENCH_RIEMANN)
using Policy = RiemannSymmetry;
static_assert(Tensor<double, 4, 4, Policy>::size == 20);
#elif defined(BENCH_WEYL)
using Policy = WeylSymmetry;
static_assert(Tensor<double, 4, 4, Policy>::size == 10);
#elif defined(BENCH_PAIR)
constexpr TensorPrototype A{};
using Policy = TensorSymmetry<A(I, J, K, L) - A(J, I, K, L)>;
static_assert(Tensor<double, 4, 4, Policy>::size == 96);
#endif

#if defined(BENCH_RIEMANN) || defined(BENCH_WEYL) || defined(BENCH_PAIR)
using Output = Tensor<double, 4, 4, Policy>;
Output project(Input const &x) {
    return enforceSymmetry(x(I, J, K, L));
}

double readComponent(Output const &x, int a, int b, int c, int d) {
    return x[a, b, c, d];
}
#endif
