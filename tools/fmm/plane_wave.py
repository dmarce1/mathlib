"""Emit the Greengard–Rokhlin exponential translation for the 3D Laplace kernel.

See Acta Numerica 6 (1997), section 7, doi:10.1017/S0962492900002725.
The radial rule is Gauss–Laguerre and the periodic angular rule is trapezoidal.
"""

from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, cos, factorial, gcd, lcm, pi, sin
from pathlib import Path
from string import Template

from cartesian.types import indices


def laguerre_rule(count):
    """Nodes and weights for the unweighted radial integral, w_j exp(lambda_j)."""
    # Golub–Welsch: the Laguerre Jacobi matrix has diagonal 2i+1 and
    # off-diagonal i. A Sturm count brackets each of its positive eigenvalues.
    def eigenvalues_below(x):
        pivot = 1 - x
        below = 0
        for i in range(1, count):
            if pivot == 0:
                pivot = -1e-300
            below += pivot < 0
            pivot = 2 * i + 1 - x - i * i / pivot
        return below + (pivot < 0)

    rule = []
    for j in range(count):
        low, high = 0.0, 4.0 * count
        while True:
            x = (low + high) / 2
            if x == low or x == high:
                break
            if eigenvalues_below(x) <= j:
                low = x
            else:
                high = x
        # Polish the straddled eigenvalue before computing w_j. The factor
        # n / x in L'_n = n (L_n - L_{n-1}) / x magnifies roundoff near zero.
        with localcontext() as context:
            context.prec = 48
            root = Decimal(x)
            for step in range(3):
                previous, current = Decimal(1), 1 - root
                for i in range(1, count):
                    previous, current = current, ((2*i + 1 - root)*current - i*previous) / (i + 1)
                derivative = count * (current - previous) / root
                if step < 2:
                    root -= current / derivative
            rule.append((float(root), float(root.exp() / (root * derivative**2))))
    return rule


def storage_index(alpha, degree):
    x, y, z = alpha
    rank = x + y + z
    if alpha == (0, 0, 2):
        return (degree + 1) ** 2
    return rank * rank + x + (rank + 1 if z else 0)


def tensor_components(alpha, degree, quadrupole_trace):
    """Expand a Cartesian STF component in CosmicTiger's independent entries."""
    x, y, z = alpha
    if quadrupole_trace and alpha == (0, 0, 2):
        yield storage_index(alpha, degree), 1
        return
    pairs, remainder = divmod(z, 2)
    for j in range(pairs + 1):
        entry = (x + 2 * j, y + 2 * (pairs - j), remainder)
        yield storage_index(entry, degree), (-1) ** pairs * comb(pairs, j)


def wave_components(alpha, axis):
    """Reduce (q_u,q_v,q_w)^alpha by q_v^2 = -q_u^2-q_w^2."""
    a, b, c = (alpha[(axis + i) % 3] for i in (1, 2, 0))
    rank = a + b + c
    pairs, remainder = divmod(b, 2)
    for j in range(pairs + 1):
        u = a + 2 * j
        slot = rank * rank + u + (rank + 1 if remainder else 0)
        yield slot, (-1) ** pairs * comb(pairs, j)


def linear_form(terms, array):
    terms = sorted((i, Fraction(c)) for i, c in terms.items() if c)
    denominator = lcm(*(c.denominator for _, c in terms))
    integers = [int(c * denominator) for _, c in terms]
    common = gcd(*integers)
    pieces = []
    for (i, _), multiple in zip(terms, integers):
        factor = abs(multiple) // common
        term = f'{array}[{i}]'
        if factor != 1:
            term = f'Real({factor}) * {term}'
        pieces.append((' - ' if multiple < 0 else ' + ') + term)
    expression = ''.join(pieces)
    expression = ('-' if expression.startswith(' - ') else '') + expression[3:]
    ratio = Fraction(common, denominator)
    if ratio != 1:
        expression = f'(Real({ratio.numerator}) / Real({ratio.denominator})) * ({expression})'
    return expression


def conversions(degree, with_trace):
    """Precontract the angular polynomials, once per box and signed axis."""
    outgoing, incoming = [], []
    for axis in range(3):
        matrices = defaultdict(lambda: defaultdict(Fraction))
        for n in range(degree):
            for x in range(n + 1):
                for y in range(n - x + 1):
                    z = n - x - y
                    alpha = (x, y, z)
                    scale = Fraction(1, factorial(x) * factorial(y) * factorial(z))
                    for slot, wave in wave_components(alpha, axis):
                        for index, tensor in tensor_components(alpha, degree - 1, with_trace):
                            matrices[slot][index] += scale * wave * tensor
        outgoing.append(f'    case {axis}:')
        for slot, terms in sorted(matrices.items()):
            outgoing.append(f'        angular[{slot}] = {linear_form(terms, "moment")};')
        outgoing.append('        break;')

        incoming.append(f'    case {axis}:')
        entries = [alpha for n in range(degree + 1) for alpha in indices(n)]
        if with_trace:
            entries.append((0, 0, 2))
        for alpha in entries:
            index = storage_index(alpha, degree)
            expression = linear_form(dict(wave_components(alpha, axis)), 'angular')
            incoming.append(f'        local[{index}] += {expression};')
        incoming.append('        break;')
    return '\n'.join(outgoing), '\n'.join(incoming)


def generate(degree, quadrupole_trace=True, radial_nodes=None, angular_nodes=None):
    """Emit the configured header and the per-displacement cost of its diagonal."""
    radial = 32 + 4 * degree if radial_nodes is None else radial_nodes
    angles = 64 + 8 * degree if angular_nodes is None else angular_nodes
    if not 2 <= degree <= 8:
        raise ValueError('plane-wave degree must be in 2..8')
    if not 1 <= radial <= 128:
        raise ValueError('plane-wave radial node count must be in 1..128')
    if angles < 2 or angles % 2:
        raise ValueError('plane-wave angular node count must be even and at least 2')
    rule = laguerre_rule(radial)
    theta = [2 * pi * i / angles for i in range(angles // 2)]
    source, target = conversions(degree, quadrupole_trace)

    def literals(values):
        return ',\n        '.join(', '.join(format(x, '.17g') for x in values[start:start+4])
                                 for start in range(0, len(values), 4))

    template = Path(__file__).with_name('plane_wave.hpp.in').read_text()
    header = Template(template).substitute(
        DEGREE=degree, RADIAL=radial, ANGLES=angles,
        NODES=literals([node for node, _ in rule]),
        WEIGHTS=literals([weight * (2 / angles) for _, weight in rule]),
        COSINES=literals([cos(t) if 4 * i != angles else 0.0 for i, t in enumerate(theta)]),
        SINES=literals([sin(t) for t in theta]), SOURCE=source, TARGET=target,
    )
    samples = radial * (angles // 2)
    return header, {
        'radial_nodes': radial, 'angular_nodes': angles, 'complex_samples': samples,
        'real_scalars_per_buffer': 2 * samples,
        'translate_add_conventional_flops': 8 * samples,
        'description': 'One complex multiply-add per stored sample. Excludes diagonal '
                       'construction and the two per-box basis conversions.',
    }
