r"""A genus-four superelliptic curve over the 5-adic field
======================================================

Let `Y/\mathbb Q_5` be the curve
`y^3=f(x)=x^6+15x^4+75x^2+62625`, as in Section 5.1.
Its six simple branch points and three unramified points at infinity
give genus four by Riemann--Hurwitz.
The model and resolving extension described in Section 5.1 are supplied
as input here.
The supplied source model has
component valuations `v_1=[v_0,v_1(x)=1/2]` and
`v_2=[v_1,v_2(x^2+5)=2]`, where `v_0` is the Gauss valuation.
Its outgoing set is the single point `(v_1,z+1)`, with `z` the
residue of `x^2/5`. Use the resolving extension `L=K(\pi)`,
`\pi^2=5`. It is totally ramified of degree two, with residue field
`\mathbb F_5`. Geometric components and nodes need not all be rational
over this residue field; adjoining `zeta_3` is unnecessary.

The identity `f=(x^2+5)^3+4\cdot5^6` explains the reduction directly.
Over `K(\pi)`, `\pi^2=5`, put `a=x/\pi`. Above the central component
the three geometric rational components are labelled by
`\lambda=y/(x^2+5)`, with `\lambda^3=1`. The two outer components
have `a=2,3` in reduction. On each, `t=(x^2+5)/25`, `u=y/25`
give the same smooth plane cubic `E: u^3=t^3+4`. The source branch
points have `t^3=1`, which is separable and splits over `\mathbb F_{25}`.
The three points at infinity of each cubic have `u/t=\lambda` and
join it to the corresponding central components. Thus the graph has
five geometric vertices and six edges, all oriented from the central
components to the outer ones. This is the author's supplied model;
the example does not construct a model or certify semistability.

Inertia exchanges the two elliptic components, fixes `t,u,\lambda`,
and acts as -1 on the two-dimensional graph cohomology. Frobenius
permutes the central labels by `\lambda\mapsto\lambda^5`. Consequently
`W_0=\chi\otimes(1\oplus\eta)`, where `\chi` is the character of
`K(sqrt(5))/K` and `\eta` is the unramified quadratic character.
Also `W_1=(1\oplus\chi)\otimes H^1(E)`. Direct counts give
`#E(\mathbb F_{5^r})=6,36,126,576` for `r=1,2,3,4`; hence the
arithmetic Frobenius polynomial of `H^1(E)` is `T^2+1/5`.
The complete result has dimension eight and monodromy rank two:
`W_1\oplus(W_0\otimes\mathrm{sp}_2)`. These checks use the explicit
equations and independent point counts.

IMPLEMENTATION:

``section5_1_fixture`` supplies the two native function-field valuations
and the stated branch. ``check_section5_1_model`` checks residue equations
and branch degrees over the explicit field `K(sqrt(5))`, and counts the
cubic independently by enumeration. ``section5_1_example`` calls the
finite-cover adapter and compares full Weil traces, without
requiring canonical Artin/unramified factors. It explicitly selects the
existing Magma oracle for `T^2-5`. Full verification certifies the ramified
fixed-field identifications by Hensel bounds. The geometric hypotheses
remain supplied assumptions. Explicit candidate mode omits the field
certificates and remains conditional in the returned metadata.

EXAMPLES::

    sage: from examples.genus_four import section5_1_example
    sage: WD, data, r = section5_1_example(verification='full')  # optional - magma, long time
    sage: WD.dimension(), r['weight_dimensions'], r['monodromy_rank']  # optional - magma, long time
    (8, [2, 4], 2)
    sage: r['elliptic_points'], r['verification']  # optional - magma, long time
    ([6, 36, 126, 576], 'full')

Run from code/ with full field verification::

    PYTHONPATH=. sage -python examples/genus_four.py
"""

import argparse
from collections import Counter

from sage.all import (
    FunctionField, GaussValuation, GF, NumberField, PolynomialRing,
    QQ, QQbar, prod,
)
from sage.env import SAGE_VERSION

from examples.elliptic_curves import _trace
from wd_representations_of_curves.covers import (
    cover_components, weil_deligne_representation_of_cover,
)
from wd_representations_of_curves.galois_data import LocalGaloisData
from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine,
)
from wd_representations_of_curves.reduction import (
    base_change_components, lift_outgoing_branches, reduction_degrees,
)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def section5_1_fixture():
    r"""Supply the source valuations and outgoing point of Section 5.1.

    INPUT: none.

    OUTPUT: ``(base, inclusion, V, B)`` with hand-specified branches,
    over the original `\mathbb{Q}` with its normalized 5-adic valuation.

    ALGORITHM: extend the stated inductive valuations on `\mathbb{Q}[x]` to
    `\mathbb{Q}(x)`, and take the native closed-point valuation at `z+1`.

    EXAMPLES::

        sage: from examples.genus_four import section5_1_fixture
        sage: base, i, V, B = section5_1_fixture()
        sage: x = i.domain().gen()
        sage: [(v(x), v(x^2+5)) for v in V]
        [(1/2, 1), (1/2, 2)]
        sage: V[0].reduce((x^2+5)/5) == V[0].residue_field().gen()+1
        True
        sage: B[0][1](V[0].reduce((x^2+5)/5))
        1
    """
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y**3-(x**6+15*x**4+75*x**2+62625), 'y')
    vK = QQ.valuation(5)
    g = GaussValuation(X._ring, vK)
    v1 = g.augmentation(X._ring.gen(), QQ(1)/2)
    v2 = v1.augmentation(X._ring.gen()**2+5, 2)
    V = [X.valuation(v1), X.valuation(v2)]
    D = V[0].residue_field()
    return (QQ, vK), F.coerce_map_from(X), V, [(V[0], D.valuation(D.gen()+1))]


def check_section5_1_model(*, fallback=None):
    r"""Check the supplied geometry independently of WD reconstruction.

    INPUT:

    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    Use the fixed model in :func:`section5_1_fixture`.

    OUTPUT: a dictionary of original and resolved component/branch
    degrees, genera, geometric vertex and edge counts, and point counts
    of the common elliptic component over residue degrees one to four.

    ALGORITHM: use exact native residue maps after adjoining `sqrt(5)`.
    Check the central cube-root labels, the two distinct outer residues
    of `x/sqrt(5)`, and the common cubic equation. The remaining quadratic
    constant fields split over `F_25`. Count the cubic's affine points
    directly, adding its points at infinity. This checks the explicit
    model; it is not a general test of the adapter's geometric hypotheses.

    EXAMPLES::

        sage: from examples.genus_four import check_section5_1_model
        sage: r = check_section5_1_model()  # long time
        sage: r['geometric_vertices'], r['geometric_edges'], r['elliptic_points']  # long time
        (5, 6, [6, 36, 126, 576])
    """
    base, i, V, B = section5_1_fixture()
    F, x = i.codomain(), i(i.domain().gen())
    t = PolynomialRing(QQ, 'T').gen()
    f = t**6+15*t**4+75*t**2+62625
    assert f == (t*t+5)**3+4*5**6 and f.gcd(f.derivative()) == 1
    cs = cover_components(i, V, fallback=fallback)
    bs = lift_outgoing_branches(B, cs)
    original = sorted((C.field_of_constants_degree(), C.genus()) for C in cs)
    assert original == [(1, 0), (1, 1), (2, 0)]
    original_branches = sorted(b.absolute_degree() for b in bs)
    assert original_branches == [1, 2]
    L = NumberField(t*t-5, 'pi')
    ds = base_change_components(
        [C.valuation_extension().valuation() for C in cs], L, L.valuation(5),
        fallback=fallback)
    es = lift_outgoing_branches(bs, ds)
    dv, de = reduction_degrees(ds, es)
    resolved = sorted((C.field_of_constants_degree(), C.genus()) for C in ds)
    assert resolved == [(1, 0), (1, 1), (1, 1), (2, 0)]
    assert sorted(de) == [1, 1, 2, 2]
    centres = []
    for C in ds:
        w = C.valuation_extension()
        j = w.embedding(F)
        if C.genus() == 1:
            tb = C.reduce(j((x*x+5)/25))
            ub = C.reduce(j(F.gen()/25))
            assert ub**3 == tb**3+4
            centres.append(GF(5)(C.reduce(j(x)/w.embedding(L)(L.gen()))))
        else:
            label = C.reduce(j(F.gen()/(x*x+5)))
            assert label**3 == 1
    assert sorted(centres) == [2, 3]
    counts = []
    for r in range(1, 5):
        k = GF(5**r, 'b')
        cubes = Counter(a**3 for a in k)
        counts.append(int(sum(cubes[a**3+4] for a in k)+cubes[k.one()]))
    assert counts == [6, 36, 126, 576]
    assert sum(dv) == 5 and sum(de) == 6
    return dict(original_components=original, original_branches=original_branches,
                resolved_components=resolved, resolved_branches=sorted(de),
                geometric_vertices=int(sum(dv)), geometric_edges=int(sum(de)),
                elliptic_points=counts)


def section5_1_example(*, verification, precision=60, fallback=None):
    r"""Compute the complete genus-four WD representation of Section 5.1.

    INPUT:

    - ``verification`` -- required choice of ``'full'`` or ``'candidate'``;
      full verification includes Hensel certificates for ramified queries;
    - ``precision`` -- exact integer (default 60); Magma working precision;
    - ``fallback`` -- optional residual-factorization callable (default
      ``None``); native Sage factorization is attempted first.

    OUTPUT: ``(WD, metadata, report)``. Metadata is the unmodified adapter
    output; the report adds independent geometry, weight dimensions,
    inertia traces, monodromy rank, Frobenius polynomials and field metadata.

    ALGORITHM: check the supplied geometry, invoke the cover adapter with the stated
    tame-cover hypotheses, and compare both reconstructed characters with
    the graph and elliptic counts. Inertia has multiplicities `(0,2)`
    in weight zero and `(2,2)` in weight one; both Frobenius orbits have
    length one. Thus each weight needs the same four positive traces,
    at degrees one and two. Counts through degree four give extra checks.
    Artin/unramified factors are not required to be canonical.

    EXAMPLES: see the module introduction for a fully verified field run.
    """
    report = check_section5_1_model(fallback=fallback)
    base, i, V, B = section5_1_fixture()
    model = ModelOfProjectiveLine(V)
    t = PolynomialRing(QQ, 'T').gen()
    oracle = LocalGaloisData(5, t*t-5, precision=precision)
    operation = lambda: weil_deligne_representation_of_cover(
        base, i, model, oracle, cover_hypothesis='tame_galois_closure',
        geometry='supplied', separates_branch_locus=True,
        verification=verification, fallback=fallback)
    WD, data = operation()
    (W1, n1), (W0, n0) = WD.summands()
    assert (W0.dimension(), W1.dimension(), n0, n1) == (2, 4, 2, 1)
    assert WD.dimension() == 8
    c = data['context']
    assert c is oracle.galois_context()
    assert c.group().order() == c.inertia_subgroup().order() == 2
    for h in c.inertia_subgroup():
        sign = 1 if h == c.group().one() else -1
        assert _trace(W0, h, 0) == 2*sign
        assert _trace(W1, h, 0) == 2*(1+sign)
        for r, count in enumerate(report['elliptic_points'], 1):
            g = c.frobenius()**r*h
            assert _trace(W0, g, r) == sign*(1+(-1)**r)
            assert _trace(W1, g, r) == (1+sign)*QQ(5**r+1-count)/5**r
    A = PolynomialRing(QQbar, 'T')
    polynomials = []
    for W in (W0, W1):
        assert all(rho.dimension() == 1 for rho, psi in W.summands())
        polynomials.append(t.parent()(prod(
            A.gen()-rho.character()(c.frobenius())*psi.value(1)
            for rho, psi in W.summands())))
    assert polynomials == [t*t-1, (t*t+QQ(1)/5)**2]
    rank = sum(W.dimension()*(n-1) for W, n in WD.summands())
    assert rank == report['geometric_edges']-report['geometric_vertices']+1 == 2
    assert len(data['queries']) == 12 and len(data['fields']) == 5
    assert data['verification'] == verification
    assert all(M.verification() == verification for M in data['fields'])
    # Tame inertia exchanges the elliptic components, so only one copy
    # contributes to inertia invariants. Its six F5-points give 1+5*T^2.
    assert WD.local_euler_polynomial() == 1+5*t*t
    assert WD.conductor_exponent() == 8-2 == 6
    assert WD.swan_conductor() == 0
    report.update(euler_polynomial=str(WD.local_euler_polynomial()),
                  conductor=6, swan=0, example='section5_1', p=5, sage_version=SAGE_VERSION,
                  weight_dimensions=[2, 4], monodromy_rank=int(rank),
                  inertia_traces=[[2, -2], [4, 0]],
                  arithmetic_polynomials=[str(P) for P in polynomials],
                  fields=len(data['fields']), queries=len(data['queries']),
                  field_degrees=[(int(M.ramification_index()),
                                  int(M.residue_degree())) for M in data['fields']],
                  positive_trace_bounds=[4, 8], positive_requests=[4, 4],
                  verification=data['verification'], precision=precision)
    return WD, data, report


# -----------------------------------------------------------------------------
# Command-line entry point
# -----------------------------------------------------------------------------


def main():
    """Run with full field verification, or explicitly select candidate mode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    _, _, report = section5_1_example(
        verification='candidate' if args.candidate else 'full')
    print(report, flush=True)


if __name__ == '__main__':
    from sage.doctest import DOCTEST_MODE
    if not DOCTEST_MODE:
        main()
