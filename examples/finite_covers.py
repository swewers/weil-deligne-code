r"""Weil--Deligne representations from finite covers
=================================================

The double cover `y^2=x^2-25` of the projective line over `\mathbb Q_5`
has genus zero. Blow up the source at `x=0` in the special fibre. The
source components are the Gauss valuation and the disc `v(x)=1`.
The branch points `\pm5` have distinct smooth reductions `\pm1` on
the inner component. The normalized cover has two outer rational
components and the inner conic `z^2=t^2-1`, joined at its two rational
points at infinity. The local equation at each node is unchanged by
this etale double cover near the node, so the model is semistable
over `K` itself. Its graph is a three-vertex tree with two edges.
Orienting the source edge outwards or inwards gives respectively
the source point `x=0` or the inner point at infinity; both have two
rational inverse images. These are actual outgoing branches.

The second cover is the good-reduction elliptic curve
`y^2=x^3+3x+2`. The cubic has squarefree reduction at 5 and infinity
is a separate branch point. Thus the Gauss source model separates
the branch locus and its normalization is smooth. The resolving field
is again `L=K`, and the outgoing set is empty. Independent elliptic
point counts give the arithmetic Frobenius polynomial `T^2-T/5+1/5`.

The adapter checks the rooted source model, computes its outgoing branches,
and checks the cover degree bound and exact valuation/residue data. The
preceding geometric arguments justify the remaining input assertions;
the adapter does not certify phi-semistability or branch-locus separation.
The local Galois oracle is explicitly selected and requires Magma.

EXAMPLES::

    sage: from examples.finite_covers import cover_example
    sage: r = cover_example('rational')  # optional - magma, long time
    sage: r['components'], r['branch_degrees'], r['dimension']  # optional - magma, long time
    (3, [1, 1], 0)
    sage: r['verification'], r['fields'], r['queries']  # optional - magma, long time
    ('full', 1, 2)
    sage: r = cover_example('elliptic')  # optional - magma, long time
    sage: r['dimension'], r['arithmetic_polynomial']  # optional - magma, long time
    (2, 'T^2 - 1/5*T + 1/5')

Run from code/::

    PYTHONPATH=. sage -python examples/finite_covers.py
    PYTHONPATH=. sage -python examples/finite_covers.py --candidate
"""

import argparse

from sage.all import (
    EllipticCurve, FunctionField, GaussValuation, GF, PolynomialRing,
    QQ, QQbar, prod,
)
from sage.env import SAGE_VERSION

from wd_representations_of_curves import covers
from wd_representations_of_curves.galois_data import LocalGaloisData
from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine,
)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def cover_fixture(name, orientation='outward'):
    r"""Supply the exact source models justified in the module introduction.

    INPUT:

    - ``name`` -- ``'rational'`` or ``'elliptic'``;
    - ``orientation`` -- ``'outward'`` (default) or ``'inward'`` for the rational
      example's one source edge.

    OUTPUT: ``(base, inclusion, valuations, branches)`` over `K=\mathbb{Q}_5`.
    Branches are native closed-point valuations on source residue fields.

    ALGORITHM: construct the two explicit quadratic equations and their
    indicated Gauss/disc valuations. No geometry is inferred by the code.

    EXAMPLES::

        sage: from examples.finite_covers import cover_fixture
        sage: base, i, V, B = cover_fixture('rational', 'inward')
        sage: len(V), len(B), B[0][1](B[0][1].domain().gen())
        (2, 1, -1)
    """
    if name not in ('rational', 'elliptic'):
        raise ValueError('unknown cover fixture')
    if orientation not in ('outward', 'inward'):
        raise ValueError('unknown orientation')
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    rhs = x*x-25 if name == 'rational' else x**3+3*x+2
    F = X.extension(y*y-rhs, 'y')
    vK = QQ.valuation(5)
    gauss = GaussValuation(X._ring, vK)
    V = [X.valuation(gauss)]
    B = []
    if name == 'rational':
        V.append(X.valuation(gauss.augmentation(X._ring.gen(), 1)))
        v = V[0] if orientation == 'outward' else V[1]
        D = v.residue_field()
        pi = D.gen() if orientation == 'outward' else 1/D.gen()
        B = [(v, D.valuation(pi))]
    return (QQ, vK), F.coerce_map_from(X), V, B


def cover_example(name, verification='full', *, fallback=None):
    r"""Run a complete finite-cover computation with independent checks.

    INPUT:

    - ``name`` -- ``'rational'`` or ``'elliptic'``;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for auxiliary
      fields. This function explicitly selects the Magma oracle;
    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    OUTPUT: dimensions, component/branch data, field status, exact
    arithmetic polynomial, query counts.

    ALGORITHM: use the cover adapter, then verify the tree's zero
    cohomology or the elliptic curve's Frobenius polynomial and point
    counts through degree four. See the module examples.
    """
    base, inclusion, V, B = cover_fixture(name)
    model = ModelOfProjectiveLine(V)
    T = PolynomialRing(QQ, 'T').gen()
    oracle = LocalGaloisData(5, T)
    WD, data = covers.weil_deligne_representation_of_cover(
        base, inclusion, model, oracle, cover_hypothesis='degree_at_most_p',
        geometry='branch_separating', separates_branch_locus=True,
        verification=verification, fallback=fallback)
    cs, bs = data['cover']['components'], data['cover']['branches']
    (W1, n1), (W0, n0) = WD.summands()
    assert (n1, n0, W0.dimension()) == (1, 2, 0)
    assert WD.dimension() == W1.dimension() == (0 if name == 'rational' else 2)
    assert [C.genus() for C in cs] == ([0, 0, 0] if name == 'rational' else [1])
    assert [b.absolute_degree() for b in bs] == ([1, 1] if name == 'rational' else [])
    assert data['context'] is oracle.galois_context()
    assert data['verification'] == verification
    assert all(M.verification() == verification for M in data['fields'])
    A = PolynomialRing(QQbar, 'T')
    arithmetic = T.parent()(prod(A.gen()-psi.value(1)
                                 for _, psi in W1.summands()))
    if name == 'elliptic':
        assert arithmetic == T*T-T/5+QQ(1)/5
        assert base[1](EllipticCurve(QQ, [3, 2]).discriminant()) == 0
        for r in range(1, 5):
            count = EllipticCurve(GF(5**r, 'b'), [3, 2]).cardinality()
            assert sum(psi.value(-r) for _, psi in W1.summands()) == 5**r+1-count
    assert len(data['fields']) == (1 if name == 'rational' else 2)
    assert len(data['queries']) == (2 if name == 'rational' else 4)
    return dict(example=name, sage_version=SAGE_VERSION,
                components=len(cs), branch_degrees=[int(b.absolute_degree())
                                                    for b in bs],
                dimension=int(WD.dimension()), verification=data['verification'],
                arithmetic_polynomial=str(arithmetic),
                fields=len(data['fields']), queries=len(data['queries']))


def main():
    """Run both covers with explicit fixed-field verification selection."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    for name in ('rational', 'elliptic'):
        print(cover_example(name, 'candidate' if args.candidate else 'full'))


if __name__ == '__main__':
    from sage.doctest import DOCTEST_MODE
    if not DOCTEST_MODE:
        main()
