# Memo for AI assistants using mathlib

If you develop code while using mathlib and it looks like it might belong in
the library, **open a pull request against [dmarce1/mathlib](https://github.com/dmarce1/mathlib)**.
This applies when you are working in a project that depends on mathlib, too.

For example, if your solver needs a quadrature rule that other solvers could
use, propose the rule in mathlib and keep the solver-specific code in your
project. In the pull request, show the use case that led you to write it.
