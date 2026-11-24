r"""The Weil--Deligne representation of a good-reduction elliptic curve
====================================================================

Let `Y/\mathbb Q_5` be the smooth projective elliptic curve
`y^2=x^3+3x+2`. Its integral Weierstrass discriminant is a 5-adic unit.
Thus its smooth model has one component, no nodes and no outgoing
branches, and is resolved by `L=K`. Section 2 of the manuscript gives
`W_0=0`, `\mathrm{WD}(H^1(Y))=W_1\otimes\mathrm{sp}_1` and `N=0`.
The five points of its reduction give geometric Frobenius polynomial
`T^2-T+5`, hence arithmetic polynomial `T^2-T/5+1/5`.

Supply the Gauss component and empty branch set to the coordinator,
using the trivial resolving extension and full fixed-field verification.
Independent Sage elliptic-curve counts test Frobenius powers beyond the
two used in reconstruction. The local Euler polynomial is `1-T+5T^2`;
both the conductor and Swan conductor are zero.

EXAMPLES::

    sage: from examples.good_reduction import good_reduction_example
    sage: r = good_reduction_example()  # optional - magma, long time
    sage: r['dimension'], r['weight_zero_dimension'], r['verification']  # optional - magma, long time
    (2, 0, 'full')
    sage: r['points'], r['field_residue_degrees']  # optional - magma, long time
    ([5, 35, 140, 595], [1, 2])

Run from code/; both commands explicitly use the local Magma oracle::

    PYTHONPATH=. sage -python examples/good_reduction.py
    PYTHONPATH=. sage -python examples/good_reduction.py --candidate
"""

import argparse

from sage.all import (
    EllipticCurve, FunctionField, GaussValuation, GF, PolynomialRing,
    QQ, QQbar, prod,
)
from sage.env import SAGE_VERSION

from wd_representations_of_curves import compute
from wd_representations_of_curves.galois_data import LocalGaloisData


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def good_reduction_example(verification='full', *, fallback=None):
    r"""Compute and independently check the good-reduction example.

    INPUT:

    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for auxiliary
      fields. Calling this function explicitly selects the Magma oracle;
    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    OUTPUT:

    A dictionary of exact polynomial strings, dimensions, independent point
    counts, Euler polynomial, conductor and Swan conductor, verification status
    and field/query counts.

    ALGORITHM: call the coordinator on the smooth model and compare
    dimension, inertia and arithmetic/geometric Frobenius with Sage's
    independent elliptic-curve implementation. Count over degrees 1--4,
    including the point at infinity. See the module example.
    """
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-x**3-3*x-2, 'y')
    vK = QQ.valuation(5)
    v = X.valuation(GaussValuation(X._ring, vK)).extension(F)
    E = EllipticCurve(QQ, [3, 2])
    assert vK(E.discriminant()) == 0
    T = PolynomialRing(QQ, 'T').gen()
    oracle = LocalGaloisData(5, T)
    WD, data = compute.weil_deligne_representation(
        (QQ, vK), F, [v], [], oracle,
        invariant_orientation=True, verification=verification, fallback=fallback)

    (W1, n1), (W0, n0) = WD.summands()
    assert WD.dimension() == 2*E.genus() == 2
    assert (n1, n0, W1.dimension(), W0.dimension()) == (1, 2, 2, 0)
    c = oracle.galois_context()
    assert data['context'] is c and WD.base_field() is c.base_field()
    assert all(rho.context() is c and rho.dimension() == 1
               for rho, _ in W1.summands())
    A = PolynomialRing(QQbar, 'T')
    arithmetic = T.parent()(prod(A.gen()-psi.value(1)
                                 for _, psi in W1.summands()))
    geometric = T.parent()(EllipticCurve(GF(5), [3, 2]).frobenius_polynomial())
    assert geometric == T*T-T+5
    assert arithmetic == T*T-T/5+QQ(1)/5
    counts = []
    for r in range(1, 5):
        count = EllipticCurve(GF(5**r, 'b'), [3, 2]).cardinality()
        counts.append(int(count))
        trace = sum(rho.character()(c.frobenius()**r)*psi.value(r)
                    for rho, psi in W1.summands())
        assert trace == QQ(5**r+1-count)/5**r
        assert sum(psi.value(-r) for _, psi in W1.summands()) == 5**r+1-count
    assert len(data['fields']) == 2 and len(data['queries']) == 4
    assert oracle.diagnostics()['galois_computations'] == 1
    assert WD.local_euler_polynomial() == 1-E.ap(5)*T+5*T*T
    assert WD.conductor_exponent() == E.local_data(5).conductor_valuation() == 0
    assert WD.swan_conductor() == 0
    return dict(euler_polynomial=str(WD.local_euler_polynomial()),
                conductor=0, swan=0, sage_version=SAGE_VERSION,
                dimension=int(WD.dimension()),
                weight_zero_dimension=int(W0.dimension()),
                arithmetic_polynomial=str(arithmetic),
                geometric_polynomial=str(geometric), points=counts,
                verification=data['verification'],
                field_residue_degrees=[int(M.residue_degree())
                                       for M in data['fields']],
                field_verifications=[M.verification() for M in data['fields']],
                queries=len(data['queries']), fields=len(data['fields']))


def main():
    """Run the actual curve computation with explicit verification selection."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    print(good_reduction_example('candidate' if args.candidate else 'full'))


if __name__ == '__main__':
    from sage.doctest import DOCTEST_MODE
    if not DOCTEST_MODE:
        main()
