"""Emit header-only mathlib operators from CosmicTiger's optimized expressions."""
import re
from pathlib import PurePosixPath

from .constants import hoistConstants
from .sources import singleOrderApi


def coefficient_types(degree, trace):
    lines = [
        '#pragma once', '', '#include <mathlib/fmm/detail/cartesian.hpp>', '',
        'namespace mathlib::fmm::cartesian {',
    ]
    for name, rank in (('Multipole', degree - 1), ('Expansion', degree), ('Green', degree)):
        base = f'detail::Coefficients<Real, {rank}, {str(trace).lower()}>'
        lines.extend([
            'template <class Real>',
            f'struct {name} : {base} {{',
            f'    using {base}::operator=;',
            '};',
        ])
    lines.extend(['template <class Real> using Derivatives = Green<Real>;', '}', ''])
    return '\n'.join(lines)


def mathlib_headers(outputs, degree, trace):
    """Keep typed operators inline and use standard-layout indexed coefficients."""
    outputs = singleOrderApi(outputs, degree, splitImplementations=False)
    result = {}
    variables = {'M': degree - 1, 'Mi': degree - 1, 'Mo': degree - 1,
                 'L': degree, 'Li': degree, 'Lo': degree, 'output': degree, 'G': degree}
    helpers = {'broadcast': 'broadcast', 'fma': 'fused', 'sqrt': 'squareRoot',
               'select': 'choose', 'max': 'maximum'}

    for path, cpp in outputs.items():
        if path == 'cartesian_tracefree_types.hpp':
            cpp = coefficient_types(degree, trace)
        elif path.endswith('.hpp'):
            # Every generated operator lives alongside its geometry, types and
            # configuration. The portable include tree can be moved as a unit.
            depth = len(PurePosixPath(path).parents) - 1
            root_prefix = '../' * depth
            def include(match):
                header = match[1].removeprefix('cosmictiger/')
                if header.startswith('gravity/kernels/'):
                    return '#include "' + root_prefix + header.removeprefix('gravity/kernels/') + '"'
                if header == 'gravity/fmm_order.hpp':
                    return ''
                if header == 'gravity/fmm_types.hpp':
                    return '#include "' + root_prefix + 'cartesian_tracefree_types.hpp"'
                if header in ('cuda/cuda_export.hpp', 'math/simd_math.hpp', 'math/vector3.hpp'):
                    return '#include <mathlib/fmm/detail/cartesian.hpp>'
                raise ValueError(f'unrecognized FMM include {header}')
            cpp = re.sub(r'#include <(cosmictiger/[^>]+)>', include, cpp)
            seen = set()
            lines = []
            for line in cpp.splitlines():
                if line.startswith('#include'):
                    if line in seen:
                        continue
                    seen.add(line)
                lines.append(line)
            cpp = '\n'.join(lines) + '\n'
            cpp = hoistConstants(cpp).replace('SimdScalar<Real>', 'detail::Scalar<Real>')
            cpp = cpp.replace('cosmictiger::gravity::cartesian', 'mathlib::fmm::cartesian')
            cpp = cpp.replace('gravity::Field', 'Field').replace('CUDA_EXPORT', 'MATHLIB_HD')
            cpp = cpp.replace('COSMICTIGER_EWALD_TABLE', 'MATHLIB_FMM_EWALD_TABLE')
            cpp = cpp.replace('using namespace math;', '')
            cpp = re.sub(r'(?<![\w:])(?:math::)?(broadcast|fma|sqrt|select|max)(?=[(<])',
                         lambda match: 'detail::' + helpers[match[1]], cpp)
            cpp = re.sub(r'\b(M|Mi|Mo|L|Li|Lo|output|G)\.zz\b',
                         lambda match: f'{match[1]}[{(variables[match[1]] + 1) ** 2}]', cpp)
        result[path] = cpp

    headers = ['cartesian_tracefree_config.hpp', 'cartesian_tracefree_types.hpp',
               *(f'cartesian_tracefree/{op}.hpp' for op in
                 ('p2m', 'm2m', 'm2l', 'l2l', 'l2p', 'p2l', 'm2p'))]
    result['cartesian_tracefree.hpp'] = '#pragma once\n\n' + ''.join(
        f'#include "{header}"\n' for header in headers)
    return result
