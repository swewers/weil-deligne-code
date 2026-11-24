r"""Elliptic curves with monodromy and wild inertia
===============================================

Let `Y_p/\mathbb Q_p` be the Legendre curve
`y^2=x(x-1)(x-p)`, for `p=5` or `3`. Blow up the source projective
line at `x=0` in the special fibre. Its two component valuations are
the Gauss valuation and the disc `v(x)=1`. The branch sections `0,p`
meet the inner component at `t=0,1`, where `t=x/p`; the sections
`1,\infty` meet the outer component away from its node at `x=0`.
Thus the model separates all four branch points.

The normalized outer component has equation `z^2=x-1`, with `z=y/x`;
the inner component has equation `w^2=t(1-t)`, with `w=y/p`.
Both are smooth conics with rational points `(x,z)=(1,0)` and
`(t,w)=(0,0)`, respectively. Near the source node write `u=x`,
`v=p/x`, so `uv=p`. The cover equation is
`z^2=(u-1)(1-v)`. Modulo `(u,v)` it is `z^2=-1`, with invertible
derivative `2z`. The cover is therefore etale near the node, giving
two geometric nodes of thickness one. Away from these nodes the
simple, separated branch sections give smooth points. This verifies
phi-semistability over `K` itself, not merely a predicted graph count.
Sage's independent elliptic local-data calculation confirms type `I_2`,
minimal discriminant valuation two and unit `c_4`.

The two vertices are fixed by Frobenius. At 5 the two edges are fixed;
at 3 they are exchanged. Neither action inverts an edge: each branch
remains on its fixed component. Either source orientation is invariant
under the full Galois action. Hence Section 2 gives `W_1=0` and
`W_0` unramified of dimension one, with arithmetic Frobenius value
`\epsilon=+1` or `-1`, respectively. The result is
`W_0\otimes\mathrm{sp}_2`, with dimension two, monodromy rank one
and underlying arithmetic eigenvalues `\epsilon,\epsilon/p`.

A separate wild example is `y^2=2(4x^3-4x+1)` over `\mathbb Q_2`.
Over `L=K(\pi)`, `\pi^2=2`, the change `u=(y/\pi-1)/2` gives
the good elliptic curve `E_0: u^2+u=x^3-x`, of discriminant 37.
The nontrivial inertia element sends `u` to `-u-1`, elliptic negation.
Consequently `W_0=0`, `N=0`, and `W_1=\chi\otimes H^1(E_0)` for
the ramified quadratic character `\chi`. Its inertia trace is `-2`.
The geometric Frobenius polynomial of `E_0` is `T^2+2T+2`, so its
arithmetic polynomial is `T^2+T+1/2`. This example uses the Section 3
core directly: no branch-locus separation for the source double cover
is asserted at residue characteristic two.

IMPLEMENTATION:

The functions below supply explicit models and independently check their
geometry before invoking the coordinator or cover adapter. The
multiplicative examples compare `L=K` with an unramified quadratic
resolving extension using full Weil traces. Their Euler polynomials are
`1-T` and `1+T`, and their conductors are one, with Swan conductor zero.
The wild twist has Euler polynomial one, Swan conductor four and conductor
six, independently checked by elliptic local data. Full verification uses
Hensel certificates for its ramified fixed fields. Explicit candidate mode
retains conditional attribution. Magma is used by the local Galois oracle;
no model or graph is inferred from the equation alone.

EXAMPLES::

    sage: from examples.elliptic_curves import multiplicative_example
    sage: WD, data, r = multiplicative_example()  # optional - magma, long time
    sage: r['weight_dimensions'], r['monodromy_rank'], r['eigenvalue']  # optional - magma, long time
    ([1, 0], 1, 1)
    sage: r['branch_degrees'], r['verification']  # optional - magma, long time
    ([1, 1], 'full')
    sage: WD, data, r = multiplicative_example(3, enlarged=True)  # optional - magma, long time
    sage: r['branch_degrees'], r['eigenvalue'], r['monodromy_rank']  # optional - magma, long time
    ([2], -1, 1)

Run from code/; the last flag explicitly requests conditional wild data::

    PYTHONPATH=. sage -python examples/elliptic_curves.py
    PYTHONPATH=. sage -python examples/elliptic_curves.py --candidate --wild-candidate
"""

import argparse

from sage.all import (
    EllipticCurve, FunctionField, GaussValuation, GF, NumberField,
    PolynomialRing, QQ, QQbar, matrix, prod,
)
from sage.env import SAGE_VERSION

from wd_representations_of_curves import compute, covers
from wd_representations_of_curves.galois_data import LocalGaloisData
from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine,
)
from wd_representations_of_curves.reduction import (
    base_change_components, lift_outgoing_branches,
)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def multiplicative_fixture(p=5, orientation='outward'):
    r"""Supply the two-component source model of the Legendre curve.

    INPUT:

    - ``p`` -- integer 5 (default) or 3;
    - ``orientation`` -- ``'outward'`` (default) or ``'inward'``.

    OUTPUT: ``(base, inclusion, V, B)`` with hand-specified branches.
    The outgoing source point is outer `x=0` or inner `t=\infty`.

    ALGORITHM: use the Gauss valuation and its augmentation `v(x)=1`,
    with the one node branch justified in the module introduction.

    EXAMPLES::

        sage: from examples.elliptic_curves import multiplicative_fixture
        sage: base, i, V, B = multiplicative_fixture(5, 'inward')
        sage: len(V), len(B), [v(i.domain().gen()) for v in V]
        (2, 1, [0, 1])
    """
    if p not in (3, 5) or orientation not in ('outward', 'inward'):
        raise ValueError('use p=3 or 5 and an outward or inward orientation')
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-x*(x-1)*(x-p), 'y')
    vK = QQ.valuation(p)
    g = GaussValuation(X._ring, vK)
    V = [X.valuation(g), X.valuation(g.augmentation(X._ring.gen(), 1))]
    v = V[0] if orientation == 'outward' else V[1]
    D = v.residue_field()
    pi = D.gen() if orientation == 'outward' else 1/D.gen()
    return (QQ, vK), F.coerce_map_from(X), V, [(v, D.valuation(pi))]


def check_multiplicative_model(p=5):
    r"""Check the independent elliptic invariants and reduction equations.

    INPUT:

    - ``p`` -- integer 5 (default) or 3.

    OUTPUT: a dictionary of minimal-discriminant and `c_4` valuations,
    Kodaira symbol, split sign and predicted arithmetic node degrees.

    ALGORITHM: use Sage's elliptic local data independently of the reduction service.
    Check the two conics' nonsingular quadratic forms and the squarefree
    node polynomial `z^2+1`. Together with the local equations in the
    introduction, these establish the supplied semistable model and
    graph. No output of the WD reconstruction is used as evidence.

    EXAMPLES::

        sage: from examples.elliptic_curves import check_multiplicative_model
        sage: r = check_multiplicative_model(3)
        sage: r['kodaira'], r['discriminant_valuation'], r['branch_degrees']
        ('I2', 2, [2])
    """
    if p not in (3, 5):
        raise ValueError('use p=3 or 5')
    E = EllipticCurve(QQ, [0, -1-p, 0, p, 0])
    vK = QQ.valuation(p)
    local = E.local_data(p)
    assert E.discriminant() == 16*p*p*(1-p)**2
    assert vK(local.minimal_model().discriminant()) == 2
    assert vK(E.c4()) == 0 and str(local.kodaira_symbol()) == 'I2'
    epsilon = 1 if local.has_split_multiplicative_reduction() else -1
    assert E.ap(p) == epsilon == (1 if p == 5 else -1)
    k = GF(p)
    half = k(2)**(-1)
    outer = matrix(k, [[0, -half, 0], [-half, 1, 0], [0, 0, 1]])
    inner = matrix(k, [[1, -half, 0], [-half, 0, 0], [0, 0, 1]])
    assert outer.det() != 0 and inner.det() != 0
    z = PolynomialRing(k, 'z').gen()
    node = z*z+1
    assert node.gcd(node.derivative()) == 1
    degrees = sorted(int(f.degree()) for f, multiplicity in node.factor())
    assert degrees == ([1, 1] if p == 5 else [2])
    return dict(kodaira='I2', discriminant_valuation=2, c4_valuation=0,
                eigenvalue=epsilon, branch_degrees=degrees)


def multiplicative_example(p=5, *, enlarged=False, orientation='outward',
                           verification='full', fallback=None):
    r"""Compute and check `W_0\otimes\mathrm{sp}_2` for a Legendre curve.

    INPUT:

    - ``p`` -- integer 5 (default) or 3;
    - ``enlarged`` -- boolean (default ``False``); supply an unramified quadratic
      resolving field instead of `L=K`;
    - ``orientation`` -- ``'outward'`` (default) or ``'inward'``;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for auxiliary
      fields. This function explicitly selects the Magma oracle;
    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    OUTPUT: ``(WD, metadata, report)``. Metadata includes the normalized
    cover components and branches. The report records geometry, weight dimensions,
    monodromy rank from the formal special factors, Frobenius polynomial,
    auxiliary-field degrees, verification and field metadata.

    ALGORITHM: establish the model with :func:`check_multiplicative_model`,
    invoke the cover adapter, and compare genera, node degrees, inertia and
    Frobenius traces through positive and negative degrees with the predicted graph.
    The adapter computes the outward orientation from a rooted target model.
    For ``orientation='inward'``, pass the hand-specified opposite branches
    through the normalization helpers to the Section 3 core instead.
    The original base and curve remain fixed when ``enlarged=True``;
    this does not replace `K` by its unramified quadratic extension.
    This function explicitly constructs the local Magma oracle.

    EXAMPLES: see the module examples for both Frobenius signs.
    """
    report = check_multiplicative_model(p)
    base, inclusion, V, B = multiplicative_fixture(p, orientation)
    t = PolynomialRing(QQ, 'T').gen()
    polynomial = (t*t-2 if p == 5 else t*t+1) if enlarged else t
    oracle = LocalGaloisData(p, polynomial)
    if orientation == 'outward':
        model = ModelOfProjectiveLine(V)
        WD, data = covers.weil_deligne_representation_of_cover(
            base, inclusion, model, oracle, cover_hypothesis='degree_at_most_p',
            geometry='branch_separating', separates_branch_locus=True,
            verification=verification,
            fallback=fallback)
    else:
        cs = covers.cover_components(inclusion, V, fallback=fallback)
        bs = lift_outgoing_branches(B, cs)
        WD, data = compute.weil_deligne_representation(
            base, inclusion.codomain(),
            [C.valuation_extension().valuation() for C in cs], bs, oracle,
            invariant_orientation=True, verification=verification,
            fallback=fallback)
        data['cover'] = dict(inclusion=inclusion, components=cs, branches=bs,
                             cover_hypothesis='degree_at_most_p',
                             phi_semistable_over_L=True,
                             separates_branch_locus=True,
                             invariant_orientation=True)
    (W1, n1), (W0, n0) = WD.summands()
    assert (W0.dimension(), W1.dimension(), n0, n1) == (1, 0, 2, 1)
    assert WD.dimension() == 2
    c = data['context']
    assert c is oracle.galois_context() and c.inertia_subgroup().order() == 1
    assert c.group().order() == (2 if enlarged else 1)
    epsilon = QQ(report['eigenvalue'])
    for r in (-2, -1, 0, 1, 2, 3, 4):
        assert _trace(W0, c.frobenius()**r, r) == epsilon**r
    for h in c.inertia_subgroup():
        assert _trace(W0, h, 0) == 1
    cs, bs = data['cover']['components'], data['cover']['branches']
    assert len(cs) == 2 and [C.genus() for C in cs] == [0, 0]
    assert [C.field_of_constants_degree() for C in cs] == [1, 1]
    assert sorted(b.absolute_degree() for b in bs) == report['branch_degrees']
    assert sum(b.absolute_degree() for b in bs)-len(cs)+1 == 1
    assert data['verification'] == verification
    assert all(M.verification() == verification for M in data['fields'])
    assert len(data['queries']) == 3
    assert sorted(M.residue_degree() for M in data['fields']) == (
        [1, 2] if enlarged else [1])
    assert WD.local_euler_polynomial() == 1-epsilon*t
    E = EllipticCurve(QQ, [0, -1-p, 0, p, 0])
    assert WD.conductor_exponent() == E.local_data(p).conductor_valuation() == 1
    assert WD.swan_conductor() == 0
    rank = sum(W.dimension()*(n-1) for W, n in WD.summands())
    assert rank == 1
    report.update(euler_polynomial=str(WD.local_euler_polynomial()),
                  conductor=1, swan=0, example='multiplicative', p=p, enlarged=enlarged,
                  orientation=orientation, sage_version=SAGE_VERSION,
                  weight_dimensions=[1, 0], monodromy_rank=int(rank),
                  arithmetic_polynomial=str((t-epsilon)*(t-QQ(epsilon)/p)),
                  local_polynomial=str(1-epsilon*t),
                  field_residue_degrees=[int(M.residue_degree())
                                         for M in data['fields']],
                  fields=len(data['fields']), queries=len(data['queries']),
                  positive_trace_bound=1, verification=data['verification'])
    return WD, data, report


def wild_twist_example(*, verification, precision=120, fallback=None):
    r"""Compute the quadratic twist of a good elliptic curve over `\mathbb{Q}_2`.

    INPUT:

    - ``verification`` -- required choice of ``'full'`` or ``'candidate'``;
      full verification includes Hensel certificates for ramified queries;
    - ``precision`` -- exact integer (default 120); Magma working precision;
    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    Candidate field attribution remains conditional.

    OUTPUT: ``(WD, metadata, report)`` as above, with `W_0=0`, `N=0`,
    and `W_1` the quadratic twist of the good elliptic representation.

    ALGORITHM: normalize the Gauss source in the cover over `K` and
    independently exhibit good reduction over the exact `K(sqrt(2))`.
    Supply its component valuation and empty outgoing set directly to
    the coordinator. Compare inertia and mixed Frobenius/inertia traces with elliptic
    negation and independent point counts for `u^2+u=x^3-x`. The use of
    ``cover_components`` asserts no Section 4 branch-locus separation.
    Calling this function explicitly selects the local Magma oracle.

    EXAMPLES::

        sage: from examples.elliptic_curves import wild_twist_example
        sage: WD, data, r = wild_twist_example(verification='full')  # optional - magma, long time
        sage: r['weight_dimensions'], r['monodromy_rank'], r['inertia_traces']  # optional - magma, long time
        ([0, 2], 0, [2, -2])
        sage: r['verification'], r['good_curve_points']  # optional - magma, long time
        ('full', [5, 5, 5, 25])
    """
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-2*(4*x**3-4*x+1), 'y')
    vK = QQ.valuation(2)
    vX = X.valuation(GaussValuation(X._ring, vK))
    source, = covers.cover_components(
        F.coerce_map_from(X), [vX], fallback=fallback)
    vY = source.valuation_extension().valuation()
    t = PolynomialRing(QQ, 'T').gen()
    L = NumberField(t*t-2, 'pi')
    C, = base_change_components([vY], L, L.valuation(2), fallback=fallback)
    w = C.valuation_extension()
    u = (w.embedding(F)(F.gen())/w.embedding(L)(L.gen())-1)/2
    xbar, ubar = C.reduce(w.embedding(F)(F(x))), C.reduce(u)
    assert ubar**2+ubar == xbar**3-xbar
    assert C.genus() == C.field_of_constants_degree() == 1
    E0 = EllipticCurve(QQ, [0, 0, 1, -1, 0])
    assert E0.discriminant() == 37 and E0.has_good_reduction(2)
    assert E0.quadratic_twist(2) == EllipticCurve(QQ, [-4, 2])
    assert source.genus() == 0  # The quotient by elliptic negation.
    oracle = LocalGaloisData(2, t*t-2, precision=precision)
    operation = lambda: compute.weil_deligne_representation(
        (QQ, vK), F, [vY], [], oracle, invariant_orientation=True,
        verification=verification, fallback=fallback)
    WD, data = operation()
    (W1, n1), (W0, n0) = WD.summands()
    assert (W0.dimension(), W1.dimension(), n0, n1) == (0, 2, 2, 1)
    assert WD.dimension() == 2
    c = data['context']
    assert c.group().order() == c.inertia_subgroup().order() == 2
    chi = lambda h: 1 if h == c.group().one() else -1
    for h in c.inertia_subgroup():
        assert _trace(W1, h, 0) == 2*chi(h)
    counts = []
    for r in range(1, 5):
        count = EllipticCurve(GF(2**r, 'b'), [0, 0, 1, -1, 0]).cardinality()
        counts.append(int(count))
        for h in c.inertia_subgroup():
            g = c.frobenius()**r*h
            assert _trace(W1, g, r) == chi(g)*QQ(2**r+1-count)/2**r
    assert counts == [5, 5, 5, 25]
    assert data['verification'] == verification
    assert all(M.verification() == verification for M in data['fields'])
    assert len(data['queries']) == 8 and len(data['fields']) == 5
    assert sum(W.dimension()*(n-1) for W, n in WD.summands()) == 0
    A = PolynomialRing(QQbar, 'T')
    polynomial = t.parent()(prod(A.gen()-rho.character()(c.frobenius())
                                 *psi.value(1) for rho, psi in W1.summands()))
    assert polynomial == t*t+chi(c.frobenius())*t+QQ(1)/2
    filtration = c.ramification_filtration()
    assert c.ramification_filtration() is filtration
    assert [(b, H.order()) for b, H in filtration] == [(2, 2)]
    assert WD.local_euler_polynomial() == 1
    assert WD.swan_conductor() == 4
    E = EllipticCurve(QQ, [-4, 2])
    assert WD.conductor_exponent() == E.conductor().valuation(2) == 6
    report = dict(euler_polynomial='1', conductor=6, swan=4,
                  lower_breaks=[(b, H.order()) for b, H in filtration],
                  example='wild_twist', p=2, sage_version=SAGE_VERSION,
                  weight_dimensions=[0, 2], monodromy_rank=0,
                  inertia_traces=[2, -2], good_curve_points=counts,
                  arithmetic_polynomial=str(polynomial), precision=precision,
                  fields=len(data['fields']), queries=len(data['queries']),
                  field_degrees=[(int(M.ramification_index()),
                                  int(M.residue_degree())) for M in data['fields']],
                  positive_trace_bound=4, verification=data['verification'])
    return WD, data, report


def main():
    """Run multiplicative examples, optionally the explicit candidate wild case."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', action='store_true')
    parser.add_argument('--wild-candidate', action='store_true')
    args = parser.parse_args()
    for p in (5, 3):
        for enlarged in (False, True):
            _, _, report = multiplicative_example(
                p, enlarged=enlarged,
                verification='candidate' if args.candidate else 'full')
            print(report, flush=True)
    if args.wild_candidate:
        _, _, report = wild_twist_example(verification='candidate')
        print(report, flush=True)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _trace(W, g, r):
    """Evaluate a Weil trace including its noncanonical unramified factors."""
    return sum(rho.character()(g)*psi.value(r) for rho, psi in W.summands())


if __name__ == '__main__':
    from sage.doctest import DOCTEST_MODE
    if not DOCTEST_MODE:
        main()
