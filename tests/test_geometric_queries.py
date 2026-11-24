r"""Geometric queries over auxiliary fields
===========================================

Let `L=\mathbb Q_5(\sqrt{5})`. The unramified quadratic field splits
the extra constants of the elliptic fixture, whereas its
ramified quadratic twist retains constant degree two. On the rational
disc fixture the twist changes two rational branches into one degree-two
point. These give independent expected degrees and projective counts
for the complete auxiliary-field geometry queries, including subgroup provenance.

The test explicitly requests the optional Magma oracle and uses exact
component and branch data. It does not construct a Weil--Deligne representation or
certify that the marked points form a semistable model's branch set.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_geometric_queries.py
"""

import shutil

import pytest

from sage.all import PolynomialRing, QQ
from geometry_fixtures import branch_fixture
from wd_representations_of_curves import reduction


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_auxiliary_fields_and_geometric_queries():
    if not shutil.which('magma'):
        pytest.skip('Magma is required for the explicitly requested local oracle')
    report = auxiliary_field_queries()
    assert report['galois_computations'] == 1
    queries = report['queries']
    assert [r['verification'] for r in queries] == [
        'full', 'full', 'candidate', 'candidate']
    assert [r['conditional'] for r in queries] == [False, False, True, True]
    assert [r['base_cardinality'] for r in queries] == [25, 25, 5, 5]
    assert [r['genera'] for r in queries] == [[1], [1, 1], [0], [1]]
    assert [r['degrees'] for r in queries] == [
        ([1], [1, 1]), ([1, 1], [2, 2]), ([1], [2]), ([2], [4])]
    assert [r['fixed_counts'] for r in queries] == [
        [(1, 2), (1, 2)], [(2, 0), (2, 4)],
        [(1, 0), (1, 2)], [(0, 0), (2, 0)]]
    assert [r['points'] for r in queries] == [
        [27, 675], [34, 1190], [6, 26], [0, 34]]


def geometric_queries(name, field=None):
    r"""Compute complete geometric queries on an arithmetic fixture.

    INPUT: a branch fixture name and an optional ``FixedFieldResult``.
    Without ``field``, use the fixture's exact number field and valuation.

    OUTPUT: a serializable report with exact valuation descriptions,
    generator values, genera, constant and branch degrees, fixed counts
    and projective point counts at powers 1 and 2.
    Verification status refers to the field's subgroup attribution.

    ALGORITHM: call the consolidated component and branch services.
    Check restrictions on field generators and a constant uniformizer,
    and preserve the identical fixed-field result through all components.
    """
    d, branch, _ = branch_fixture(name)
    F, vY = d['F'], d['vY']
    M = d['M'] if field is None else field.number_field()
    vM = d['vM'] if field is None else field.valuation()
    cs = reduction.base_change_components(
        [vY], M if field is None else field,
        vM if field is None else None)

    probes = [F.gen()] + d.get('component_probes', [])
    if F is not F.rational_function_field():
        probes.append(F(F.base_field().gen()))
    values = []
    for C in cs:
        w = C.valuation_extension()
        observed = [w(w.embedding(F)(z)) for z in probes]
        assert observed == [vY(z) for z in probes]
        assert w(w.embedding(M)(vM.uniformizer())) == vM(vM.uniformizer())
        if field is not None:
            assert w.field_model() is field
            assert w.field_verification() == field.verification()
        values.append(list(map(str, observed)))

    genera = [int(C.genus()) for C in cs]
    constant_degrees = [int(C.field_of_constants_degree()) for C in cs]
    bs = reduction.lift_outgoing_branches([branch], cs)
    counts = [reduction.normalized_fibre_counts(cs, a) for a in (1, 2)]
    degrees = reduction.reduction_degrees(cs, bs)
    fixed = [reduction.frobenius_fixed_counts(cs, bs, a) for a in (1, 2)]
    assert degrees[0] == constant_degrees
    assert [c for c, _ in counts] == [c for c, _ in fixed]
    return dict(
        name=name,
        field=str(M), field_valuation=str(vM),
        verification=None if field is None else field.verification(),
        conditional=None if field is None else not field.is_certified(),
        base_cardinality=int(cs[0].constant_base_field().cardinality()),
        function_fields=[str(C.valuation_extension().domain()) for C in cs],
        valuations=[str(C.valuation_extension().valuation()) for C in cs],
        residue_fields=[str(C.function_field()) for C in cs],
        probes=list(map(str, probes)), values=values, genera=genera,
        degrees=tuple(list(map(int, ds)) for ds in degrees),
        fixed_counts=[tuple(map(int, pair)) for pair in fixed],
        points=[int(P) for _, P in counts])


def auxiliary_field_queries():
    r"""Run geometric queries over two fields from one public local oracle.

    INPUT: none. Calling this function explicitly requests the Magma oracle.

    OUTPUT: an oracle report and four geometric-query reports retaining
    full or candidate status. No Magma residual-factorization fallback
    is used by these queries.

    ALGORITHM: take `L=\mathbb Q_5(\sqrt{5})`, with inertia generator
    `tau`. Query the unramified quadratic field using
    `H=\langle I,\mathrm{Frob}_L^2\rangle` with full verification,
    and the ramified twist using `H=\langle\tau\mathrm{Frob}_L\rangle`
    in explicit candidate mode. Reuse each field on two fixtures.
    The latter is locally isomorphic to `\mathbb Q_5(\sqrt{10})`.
    """
    from wd_representations_of_curves.galois_data import (
        LocalGaloisData, OpenGaloisSubgroup,
    )
    a = PolynomialRing(QQ, 'a').gen()
    oracle = LocalGaloisData(5, a*a-5, precision=60)
    c = oracle.galois_context()
    Q = c.finite_quotient(2)
    H = OpenGaloisSubgroup(Q, Q.group().subgroup(
        [Q.element(h, 0) for h in c.inertia_subgroup().gens()]))
    unramified = oracle.fixed_field(H, verification='full')
    H = c.frobenius_subgroup(1, c.group().gen())
    twist = oracle.fixed_field(H, verification='candidate')
    assert unramified.is_certified() and not twist.is_certified()
    assert (unramified.ramification_index(), unramified.residue_degree()) == (1, 2)
    assert (twist.ramification_index(), twist.residue_degree()) == (2, 1)
    results = [geometric_queries(name, field) for field, names in (
        (unramified, ('elliptic_split', 'positive_split')),
        (twist, ('ramified_split', 'positive_split'))) for name in names]
    assert oracle.diagnostics()['galois_computations'] == 1
    return dict(galois_computations=1, queries=results)
