r"""Degree lists and Frobenius counts of specified outgoing branches
===============================================================

The Frobenius orbit of a closed point `Q` has length
`[\kappa(Q):k_M]`, including the full component constants once.
Under the manuscript's graph hypotheses, fixed outgoing branches
minus fixed vertices plus one give the trace on graph cohomology.

These tests compare actual arithmetic degree queries with independently
specified graph actions, then feed the degree lists to the unchanged
common reconstruction. This tests its oracle contract, not semistability or
a geometric realization of the supplied graph. Compatible-tower probes
also record the precise Sage limits behind the lifting fallback.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_branch_counts.py
"""

import pytest
from sage.all import (
    CyclicPermutationGroup, FunctionField, GaussValuation, NumberField,
    PolynomialRing, QQ, QQbar, matrix,
)

from geometry_fixtures import (
    branch_fixture,
)
from wd_representations_of_curves.galois_data import GaloisContext
from wd_representations_of_curves.local_fields import LocalFieldModel
from wd_representations_of_curves.reduction import (
    base_change_components, frobenius_fixed_counts, lift_outgoing_branches,
    reduction_degrees,
)
from wd_representations_of_curves.weight_zero import (
    weight_zero_inertia_character, weight_zero_representation,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('name', [
    'rational_split', 'rational_nonsplit', 'elliptic_selected',
    'elliptic_split', 'elliptic_infinity', 'inseparable',
    'inseparable_nonrational', 'inseparable_infinity',
])
def test_compatible_extension_presentations(name):
    from wd_representations_of_curves.reduction import (
        closed_point_fibre, place_of_valuation, valuation_has_center_at,
    )
    from wd_representations_of_curves.residual_factorization import (
        _check_maps, _generators,
    )
    d, branch, _ = branch_fixture(name)
    C, = base_change_components([d['vY']], d['M'], d['vM'])
    i = C.residue_embedding(d['F'])
    D, E, v = i.domain(), i.codomain(), branch[1]
    lifts = lift_outgoing_branches([branch], [C])
    fallback = closed_point_fibre(i, v)
    assert {place_of_valuation(w) for w in fallback} == {
        b.place() for b in lifts}
    # Present the same target over the source field using the retained map.
    z = PolynomialRing(D, 'z').gen()
    if name.startswith('inseparable'):
        U = D.extension(z*z-D.gen(), 'z')
        to_E = U.hom(E.gen(), base_morphism=i)
        from_E = E.hom(U.gen())
    else:
        k = E.constant_base_field()
        U = D.extension(z.parent()(list(k.polynomial())), 'z')
        to_E = U.hom(E(k.gen()), base_morphism=i)
        constants = k.hom([U.gen()], U)
        if D is D.rational_function_field():
            from_E = E.hom(U(D.gen()), base_morphism=constants)
        else:
            from_E = E.hom(U(D.gen()), base_morphism=E.base_field().hom(
                U(D.base_field().gen()), base_morphism=constants))
    _check_maps(U, E, to_E, from_E)
    assert all(to_E(U(g)) == i(g) for g in _generators(D))
    if name == 'elliptic_infinity':
        with pytest.raises(NotImplementedError, match='infinite place'):
            v.extensions(U)
        return
    ws = v.extensions(U)
    assert len(ws) == len(lifts)
    seen = set()
    for w in ws:
        b, = [b for b in lifts
              if valuation_has_center_at(lambda g: w(from_E(g)), b.place())]
        seen.add(b.place())
        assert w.residue_field().cardinality() == b.residue_field().cardinality()
        assert w(U(v.uniformizer())) == v(v.uniformizer())
        for g in _generators(E)+[to_E(w.uniformizer())]:
            assert w(from_E(g)) == b.valuation()(g)
        # Sage cannot transport these valuations across a changed base.
        with pytest.raises(NotImplementedError, match='base field'):
            E.valuation((w, from_E, to_E))
    assert len(seen) == len(lifts)


def test_native_extensions_preferred_and_embedding_checked(monkeypatch):
    import wd_representations_of_curves.reduction as reduction
    d, branch, _ = branch_fixture('rational_split')
    cs = base_change_components([d['vY']], d['M'], d['vM'])

    def unavailable(*args, **kwds):
        raise AssertionError('native extension should suffice')

    monkeypatch.setattr(reduction, 'closed_point_fibre', unavailable)
    assert reduction_degrees(cs, lift_outgoing_branches([branch], cs)) == (
        [1], [1, 1])
    # Identical native fields do not identify a nontrivial inclusion.
    d, branch, _ = branch_fixture('inseparable')
    C, = base_change_components([d['vY']], d['M'], d['vM'])
    i = C.residue_embedding(d['F'])
    assert i.domain() is i.codomain()
    v = branch[1]
    wrong, = v.extensions(i.codomain())
    assert wrong(i(v.uniformizer())) == 2*v(v.uniformizer())
    with pytest.raises(AssertionError, match='native extension should suffice'):
        lift_outgoing_branches([branch], [C])


def test_degree_over_arithmetic_base_not_presentation_constants():
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    gv = GaussValuation(F._ring, QQ.valuation(5))
    v = F.valuation(gv.augmentation(x*x-2, 1))
    D = v.residue_field()
    C, = base_change_components([v], QQ, QQ.valuation(5))
    b, = lift_outgoing_branches([(v, D.valuation(D.gen()))], [C])
    assert C.constant_base_field().cardinality() == 5
    assert C.function_field().constant_base_field().cardinality() == 25
    assert b.place().degree() == 1
    assert b.absolute_degree() == C.field_of_constants_degree() == 2
    assert reduction_degrees([C], [b]) == ([2], [2])
    assert [frobenius_fixed_counts([C], [b], a) for a in (1, 2)] == [
        (0, 0), (2, 2)]
    # An oriented two-edge cycle has a one-dimensional, trivial H^1.
    assert all(edges-vertices+1 == 1 for vertices, edges in
               (frobenius_fixed_counts([C], [b], a) for a in (1, 2, 3)))


def test_residue_embedding_uses_chosen_constant_generator(monkeypatch):
    d, branch, _ = branch_fixture('rational_split')
    C, = base_change_components([d['vY']], d['M'], d['vM'])
    b = lift_outgoing_branches([branch], [C])[0]
    i = C.constant_base_field_embedding()
    k, E = i.domain(), i.codomain()
    j = k.hom([i(k.gen())**5], E)
    before = b.constant_base_field_embedding()
    monkeypatch.setattr(C, 'constant_base_field_embedding', lambda: j)
    after = b.constant_base_field_embedding()
    assert before.domain() is after.domain()
    assert before.codomain() is after.codomain()
    assert before(k.gen()) != after(k.gen())
    assert after(k.gen()) == b.valuation().reduce(j(k.gen()))
    assert b.absolute_degree() == 1


def test_queries_accept_empty_branches_and_validate_collections():
    d, branch, _ = branch_fixture('rational_split')
    cs = base_change_components([d['vY']], d['M'], d['vM'])
    bs = lift_outgoing_branches([branch], cs)
    assert reduction_degrees(cs, []) == ([1], [])
    assert frobenius_fixed_counts(cs, []) == (1, 0)
    with pytest.raises(ValueError, match='nonempty'):
        reduction_degrees([], [])
    with pytest.raises(TypeError, match='ComponentResidueField'):
        reduction_degrees([object()], [])
    with pytest.raises(TypeError, match='LiftedBranch'):
        reduction_degrees(cs, [branch])
    d2, branch2, _ = branch_fixture('inseparable')
    cs2 = base_change_components([d2['vY']], d2['M'], d2['vM'])
    bs2 = lift_outgoing_branches([branch2], cs2)
    with pytest.raises(ValueError, match='same exact field'):
        reduction_degrees(cs+cs2, [])
    with pytest.raises(ValueError, match='not in the supplied collection'):
        reduction_degrees(cs, bs2)
    for a in [0, -1, QQ(1)/2, 1.5]:
        with pytest.raises((ValueError, TypeError)):
            frobenius_fixed_counts(cs, bs, a)
        with pytest.raises((ValueError, TypeError)):
            bs[0].frobenius_fixed_count(a)


def test_weight_zero_with_frobenius_beyond_resolving_field():
    # One vertex and two loops interchanged by Frobenius: d:C^0->C^1 is zero.
    F = FunctionField(QQ, 'x')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    D = v.residue_field()
    branch = (v, D.valuation(D.gen()**2-2))
    a = PolynomialRing(QQ, 'a').gen()
    K, base = QQ, LocalFieldModel(5, a)
    M = NumberField(a*a-2, 'a')
    data = []
    swap = matrix(QQ, [[0, 1], [1, 0]])
    for degree, field in enumerate([K, M], 1):
        cs = base_change_components([v], field, field.valuation(5))
        bs = lift_outgoing_branches([branch], cs)
        data.append(reduction_degrees(cs, bs))
        for power in (1, 2, 3):
            vertices, edges = frobenius_fixed_counts(cs, bs, power)
            assert edges-vertices+1 == (swap**(degree*power)).trace()
    assert data == [([1], [2]), ([1], [1, 1])]
    G = CyclicPermutationGroup(1)
    context = GaloisContext(base, G, G, G.one())
    chi = weight_zero_inertia_character(
        context, lambda J: data[0], invariant_orientation=True)
    assert chi(G.one()) == 2
    requested = []

    def frobenius_data(r, h):
        requested.append(r)
        return data[r-1]

    W = weight_zero_representation(context, lambda J: data[0], frobenius_data,
                                   invariant_orientation=True)
    assert requested == [1, 2]
    for r in range(1, 7):
        assert _weil_trace(W, context, r, G.one()) == (swap**r).trace()
    assert all(rho.context() is context for rho, _ in W.summands())
    assert context.base_field() is base and context.group().order() == 1


def test_weight_zero_inertia_and_unramified_twist():
    # Inertia swaps the two loops; the chosen Frobenius fixes them.
    F = FunctionField(QQ, 'x')
    gv = GaussValuation(F._ring, QQ.valuation(5))
    v = F.valuation(gv.augmentation(F._ring.gen(), QQ(1)/2))
    D = v.residue_field()
    branch = (v, D.valuation(D.gen()-1))
    a = PolynomialRing(QQ, 'a').gen()
    base = LocalFieldModel(5, a)
    fields = [QQ, NumberField(a*a-5, 'a'), NumberField(a*a-10, 'a')]
    data = []
    for M in fields:
        cs = base_change_components([v], M, M.valuation(5))
        bs = lift_outgoing_branches([branch], cs)
        data.append(reduction_degrees(cs, bs))
    assert data == [([1], [1]), ([1], [1, 1]), ([1], [2])]
    G = CyclicPermutationGroup(2)
    context = GaloisContext(base, G, G, G.one())
    inertia_data = lambda J: data[1] if J.order() == 1 else data[0]
    chi = weight_zero_inertia_character(
        context, inertia_data, invariant_orientation=True)
    assert [chi(h) for h in [G.one(), G.gen()]] == [2, 0]

    def frobenius_data(r, h):
        assert r == 1
        return data[1] if h == G.one() else data[2]

    W = weight_zero_representation(context, inertia_data, frobenius_data,
                                   invariant_orientation=True)
    for r in range(1, 4):
        assert _weil_trace(W, context, r, G.one()) == 2
        assert _weil_trace(W, context, r, G.gen()) == 0
    assert context.base_field() is base and context.group().order() == 2


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _weil_trace(W, context, r, h):
    g = context.frobenius()**r * context.group()(h)
    return sum(QQbar(rho.character()(g))*psi.value(r)
               for rho, psi in W.summands())
