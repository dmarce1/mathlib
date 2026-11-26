#!/usr/bin/env python3
"""Regenerate independent cold-electron reference data (mpmath and SymPy required).

Run from the repository root:
    python3 tests/physics/generate_cold_bridge_reference.py --json build/cold_bridge_reference.json

The coefficient oracle uses 150 decimal digits and a scalar complex-contour
check. The finite-temperature oracle uses 100-digit scalar quadrature and
analytic derivatives under those integrals, independent of the C++ recurrence.
Neither calculation imports or executes mathlib.
"""
import json
from pathlib import Path
import mpmath as mp
import sympy as sp

mp.mp.dps=150
w=sp.Symbol('w')
a1,a2,a3=sp.symbols('a1 a2 a3')
Ds=sp.symbols('D0:9')
Cs=sp.symbols('C1:5')
delta=a1*w+a2*w**2+a3*w**3
neutral=sum(Ds[m]*delta**m/sp.factorial(m) for m in range(1,4))
neutral+=sum(Cs[k-1]*w**k*sum(Ds[2*k+m]*delta**m/sp.factorial(m) for m in range(4-k)) for k in range(1,4))
sol={}
for order,a in [(1,a1),(2,a2),(3,a3)]:
    sol[a]=sp.solve(sp.expand(neutral).coeff(w,order).subs(sol),a)[0]
free=-sum(Ds[m-1]*delta**m/sp.factorial(m) for m in range(2,5))
free-=sum(Cs[k-1]*w**k*sum(Ds[2*k-1+m]*delta**m/sp.factorial(m) for m in range(5-k)) for k in range(1,5))
coeffs=[sp.factor(sp.expand(free).coeff(w,k).subs(sol)) for k in range(1,5)]
coefficient_functions=[sp.lambdify((*Ds,*Cs),c,'mpmath') for c in coeffs]
a=sp.Symbol('a')
Dsymbolic=[sp.diff((a*a-1)**sp.Rational(3,2),a,k) for k in range(10)]
Dfunctions=[sp.lambdify(a,sp.factor(d),'mpmath') for d in Dsymbolic]
constants={'m_e':mp.mpf('9.1093837139e-28'),'c':mp.mpf('2.99792458e10'),'h':mp.mpf('6.62607015e-27'),'k_B':mp.mpf('1.380649e-16')}
m,c,h,kB=[constants[k] for k in ['m_e','c','h','k_B']]
mc2=m*c*c
K=8*mp.pi*(m*c/h)**3/3
CsNumeric=[2*(1-mp.power(2,1-2*k))*mp.zeta(2*k) for k in range(1,5)]

def primitive(a):
    q=mp.sqrt(a*a-1)
    return (a*q*(2*q*q-3)+3*mp.asinh(q))/8

def setup(n):
    q=mp.root(n/K,3)
    a=mp.sqrt(1+q*q)
    return a, a-1

def all_coefficients(n):
    a,y=setup(n)
    D=[f(a) for f in Dfunctions[:9]]
    f0=mc2*(n*y-K*primitive(a))
    return [f0]+[K*mc2*fun(*D,*CsNumeric)*(kB/mc2)**(2*k) for k,fun in enumerate(coefficient_functions,1)]

def contour_coefficients(n):
    a0,y0=setup(n)
    density=n/K
    radius=mp.mpf('1e-4')
    samples=32
    sums=[mp.mpc(0) for _ in range(4)]
    for j in range(samples):
        phase=mp.exp(2j*mp.pi*j/samples)
        w=radius*phase
        b2=y0*y0*w
        def N(a):
            return Dfunctions[0](a)+sum(C*b2**k*Dfunctions[2*k](a) for k,C in enumerate(CsNumeric,1))-density
        def derivative(a):
            return Dfunctions[1](a)+sum(C*b2**k*Dfunctions[2*k+1](a) for k,C in enumerate(CsNumeric,1))
        root=mp.findroot(N,a0,df=derivative,solver='newton',tol=mp.mpf('1e-140'),maxsteps=30)
        F=mc2*K*(density*(root-a0)-(primitive(root)-primitive(a0))-sum(C*b2**k*Dfunctions[2*k-1](root) for k,C in enumerate(CsNumeric,1)))
        for k in range(1,5):
            sums[k-1]+=F*phase**(-k)
    return [sums[k-1]/samples/radius**k*(kB/(mc2*y0))**(2*k) for k in range(1,5)]

def encode(value):
    return mp.nstr(value,100)

def generate_oracle():
    output={'precision_digits':150,'constants_cgs':{k:str(v) for k,v in constants.items()},'definition':'f(n,T)=f0(n)+f2(n) T^2+f4(n) T^4+f6(n) T^6+f8(n) T^8+O(T^10), free-energy density erg/cm^3; net-electron rest energy excluded','method':'Symbolic stationary Legendre transform of Sommerfeld grand potential through beta^8. Independent Cauchy/DFT coefficient extraction from scalar neutrality roots:32 complex points on scaled beta^2 radius1e-4. Density derivatives use high-precision differentiation of closed coefficients.','symbolic_formulas_beta2k':[str(c) for c in coeffs],'cases':[]}
    for ns in ['1e26','1e30','1e34','6e38']:
        n=mp.mpf(ns)
        coefficients=all_coefficients(n)
        contour=contour_coefficients(n)
        differences=[abs(z-f)/abs(f) for z,f in zip(contour,coefficients[1:])]
        assert max(differences)<mp.mpf('1e-80')
        derivs=[[mp.diff(lambda nn: all_coefficients(nn)[k],n,order) for order in range(4)] for k in range(5)]
        a,y=setup(n)
        T=mp.mpf(2000)
        thermal_derivatives=[sum(mp.factorial(2*k)/mp.factorial(2*k-order)*coefficients[k]*T**(2*k-order) for k in range(1,5) if 2*k>=order) for order in range(4)]
        case={'n':ns,'T_F':encode(y*mc2/kB),'T_test':'2000','T_over_TF':encode(T*kB/(y*mc2)),'coefficients':{f'f{2*k}':[encode(v) for v in derivs[k]] for k in range(5)},'coefficient_array_order':'value,d/dn,d2/dn2,d3/dn3','contour_relative_discrepancies':[encode(v) for v in differences],'thermal_T_derivatives_0_to_3':[encode(v) for v in thermal_derivatives]}
        output['cases'].append(case)
        print(ns,'max contour mismatch',encode(max(differences)),flush=True)
    return output

def finite_boundary_reference():
    """Integrate the thermal Fermi surface directly at the cold validity limit.

    For a = mu_total/(m_e c^2), beta = k_B T/(m_e c^2), and
    D_j = d^j [(a^2-1)^(3/2)]/da^j, the dimensionless pressure correction is
        beta integral_0^infinity [D_0(a+beta*x)-D_0(a-beta*x)]/(exp(x)+1) dx.
    At this point the kinetic endpoint is x approximately 1000. We truncate
    at 260, where the occupation is below 1.3e-113, before that endpoint.
    Positrons are exponentially smaller still. Ordinary pressure derivatives
    under the integrals and the fixed-density Legendre identities below give
    free-energy derivatives without differencing nearly equal cold energies.
    """
    with mp.workdps(100):
        T=mp.mpf(2000)
        yF=kB*mp.mpf('2e6')/mc2
        n=K*(yF*(yF+2))**mp.mpf('1.5')
        a0=1+yF
        beta=kB*T/mc2
        density=n/K
        points=[0,1,4,10,30,100,260]

        def quad(function):
            return mp.quad(function,points)

        def n_error(a):
            correction=beta*quad(lambda x:(Dfunctions[1](a+beta*x)-Dfunctions[1](a-beta*x))/(mp.exp(x)+1))
            return Dfunctions[0](a)+correction-density

        def sommerfeld_error(a):
            return Dfunctions[0](a)+sum(C*beta**(2*k)*Dfunctions[2*k](a) for k,C in enumerate(CsNumeric,1))-density

        # The truncated expansion supplies only a starting point. The final
        # scalar root enforces neutrality against the thermal integrals.
        seed=mp.findroot(sommerfeld_error,a0,df=Dfunctions[1],solver='newton',tol=mp.mpf('1e-90'),maxsteps=20)
        root=mp.findroot(n_error,seed,df=Dfunctions[1],solver='newton',tol=mp.mpf('1e-85'),maxsteps=20)
        residual=n_error(root)
        assert abs(residual)<mp.mpf('1e-85')
        cache={}

        def integrands(x):
            if x in cache:
                return cache[x]
            plus=[Dfunctions[j](root+beta*x) for j in range(4)]
            minus=[Dfunctions[j](root-beta*x) for j in range(4)]
            diff=[p-m for p,m in zip(plus,minus)]
            add=[p+m for p,m in zip(plus,minus)]
            weight=1/(mp.exp(x)+1)
            values=[
                beta*diff[0],
                diff[0]+beta*x*add[1],
                2*x*add[1]+beta*x*x*diff[2],
                3*x*x*diff[2]+beta*x**3*add[3],
                beta*diff[2],
                beta*diff[3],
                diff[1]+beta*x*add[2],
                2*x*add[2]+beta*x*x*diff[3],
                diff[2]+beta*x*add[3],
            ]
            cache[x]=[v*weight for v in values]
            return cache[x]

        values=[quad(lambda x:integrands(x)[j]) for j in range(9)]
        Pthermal,Pb,Pbb,Pbbb,PaaCorrection,PaaaCorrection,Pab,Pabb,Paab=values
        Paa=Dfunctions[1](root)+PaaCorrection
        Paaa=Dfunctions[2](root)+PaaaCorrection
        v=Pab/Paa
        F=K*mc2*(density*(root-a0)-(primitive(root)-primitive(a0))-Pthermal)
        Fb=-Pb
        Fbb=-Pbb+Pab*v
        Fbbb=-Pbbb+3*Pabb*v-3*Paab*v*v+Paaa*v**3
        physical=[F]+[K*mc2*g*(kB/mc2)**r for r,g in enumerate([Fb,Fbb,Fbbb],1)]
        coefficients=all_coefficients(n)
        series=[sum(mp.factorial(2*k)/mp.factorial(2*k-r)*coefficients[k]*T**(2*k-r) for k in range(1,5) if 2*k>=r) for r in range(4)]
        last=[mp.factorial(8)/mp.factorial(8-r)*coefficients[4]*T**(8-r) for r in range(4)]
        return {
            'method':'100-digit scalar Fermi-surface quadrature. Density neutrality solved by scalar Newton against thermal integrals. Grand-potential derivatives differentiated analytically under scalar integrals and transformed by implicit Legendre identities through third temperature derivative. No jets, finite differences, or mathlib routines used.',
            'n':mp.nstr(n,80),
            'T':'2000',
            'T_over_TF':'0.001',
            'beta':mp.nstr(beta,80),
            'cutoff':'260',
            'tail_note':'Discarded occupations above x=260 (<1.3e-113); lower kinetic endpoint near x=1000; positron occupation exp[-(a+1)/beta] negligible far below 100 digits.',
            'mu_kinetic':mp.nstr((root-1)*mc2,80),
            'dimensionless_neutrality_residual':mp.nstr(residual,80),
            'thermal_f_T_derivatives_0_to_3':[mp.nstr(v,80) for v in physical],
            'series_T_derivatives_0_to_3':[mp.nstr(v,80) for v in series],
            'relative_series_error':[mp.nstr((s-p)/p,80) for s,p in zip(series,physical)],
            'error_relative_to_f8_term':[mp.nstr((s-p)/term,80) for s,p,term in zip(series,physical,last)],
        }

def write_header(data, path):
    """Emit ordinary derivatives as long-double test constants."""
    def literal(value):
        text=mp.nstr(mp.mpf(value),40)
        if '.' not in text and 'e' not in text:
            text+='.'
        return text+'L'
    lines=[
        '#pragma once', '', '#include <array>', '',
        '// Generated by tests/physics/generate_cold_bridge_reference.py with 150-digit mpmath.',
        '// Independent symbolic Sommerfeld/Legendre coefficients, checked by scalar',
        '// complex-contour neutrality solves; no mathlib implementation is reused.',
        '// coefficients[k][a] = ordinary d^a f_{2k}/dn^a in CGS.',
        'namespace cold_bridge_reference {', '',
        'struct Case {', '    long double n;', '    long double fermiTemperature;',
        '    std::array<std::array<long double, 4>, 5> coefficients;', '};', '',
        'inline constexpr std::array<Case, 4> cases{{']
    for case in data['cases']:
        lines.append('    {'+literal(case['n'])+', '+literal(case['T_F'])+', {{')
        for k in range(5):
            lines.append('        {{'+', '.join(literal(v) for v in case['coefficients'][f'f{2*k}'])+'}},')
        lines.append('    }}},')
    lines.extend([
        '}};', '',
        '// True finite-temperature scalar quadrature at T/T_F = 0.001.',
        '// Entries are ordinary fixed-density derivatives of f(n,T)-f(n,0)',
        '// through third order in temperature, in CGS.',
        'struct FiniteTemperatureCase {',
        '    long double n;', '    long double T;',
        '    std::array<long double, 4> thermalTemperatureDerivatives;',
        '};', '',
        'inline constexpr FiniteTemperatureCase finiteBoundary{',
        '    '+literal(data['finite_boundary']['n'])+', '+literal(data['finite_boundary']['T'])+',',
        '    {{'+', '.join(literal(v) for v in data['finite_boundary']['thermal_f_T_derivatives_0_to_3'])+'}}',
        '};', '', '} // namespace cold_bridge_reference', ''])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--header',type=Path,default=Path(__file__).parent/'data/cold_bridge_reference.hpp')
    parser.add_argument('--json',type=Path,help='Optional complete numerical/provenance report')
    args=parser.parse_args()
    result=generate_oracle()
    result['finite_boundary']=finite_boundary_reference()
    print('Finite-boundary relative series errors:',result['finite_boundary']['relative_series_error'],flush=True)
    write_header(result,args.header)
    if args.json:
        args.json.write_text(json.dumps(result,indent=2)+'\n')
    print(args.header)
