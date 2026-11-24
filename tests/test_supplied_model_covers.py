"""Actual normalization and WD computations for supplied target models.

The Section 5.1 full trace comparison remains in test_genus_four, so it
runs once there. These tests add the nonseparating Section 5.2 computation,
Picard geometry and exact transport through negative coordinate values.
Reference values remain in examples.literature_benchmarks.
"""

import shutil

import pytest
from sage.all import (
    FunctionField, GaussValuation, NumberField, PolynomialRing, QQ,
)

from examples.elliptic_curves import _trace
from examples.literature_benchmarks import benchmark_input, benchmark_reference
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
from wd_representations_of_curves.valuation_extensions import (
    constant_extensions_of_rational_valuation,
)


@pytest.fixture(scope='module')
def paper52_result():
    if not shutil.which('magma'):
        pytest.skip('the full Section 5.2 computation requires Magma')
    data = benchmark_input('paper_5_2')
    X, model = data['F_X'], data['model']
    values, root = model.valuations(), model.root_valuation()
    F = X.extension(data['equation'], 'y')
    # Cyclic descent for a four-cycle loses enough absolute precision that
    # the backend's exact lifting checks reject the default precision 60.
    oracle = LocalGaloisData(2, data['resolving_polynomial'], precision=240)
    WD, metadata = weil_deligne_representation_of_cover(
        data['base'], F.coerce_map_from(X), model, oracle,
        cover_hypothesis='degree_at_most_p', geometry='supplied',
        separates_branch_locus=False)
    assert model.valuations() == values and model.root_valuation() is root
    assert metadata['cover']['model'] is model
    assert len(values) == 3 and root is values[0]
    h = X.gen()**2+14*X.gen()+11
    assert [v(h) for v in values] == [3, QQ(7)/2, QQ(11)/2]
    return F, WD, metadata


@pytest.mark.slow
def test_section52_full_representation_and_d4_character(paper52_result):
    F, WD, data = paper52_result
    reference = benchmark_reference('paper_5_2')
    e = reference['expected']
    (W1, n1), (W0, n0) = WD.summands()
    assert F.genus() == reference['genus'] == 2
    assert data['dimension_check'] == dict(genus=2, dimension=4, passed=True)
    assert data['verification'] == 'full'
    assert all(M.is_certified() for M in data['fields'])
    assert data['cover']['geometry_status'] == 'supplied'
    assert data['cover']['separates_branch_locus'] is False
    assert (W1.dimension(), W0.dimension(), n1, n0) == (0, 2, 1, 2)
    assert WD.dimension() == e['wd_dimension']
    rank = sum(W.dimension()*(n-1) for W, n in WD.summands())
    assert rank == e['monodromy_rank']
    assert WD.conductor_exponent() == e['conductor']
    assert WD.swan_conductor() == e['swan']
    assert (tuple(WD.local_euler_polynomial().list())
            == e['local_euler_polynomial'])
    context = data['context']
    G, I = context.group(), context.inertia_subgroup()
    assert G.order() == I.order() == 8 and not G.is_abelian()
    # Identify the central involution inside the actual oracle group.
    centre = G.center()
    assert centre.order() == 2
    z = next(g for g in centre if g != G.one())
    assert z.order() == 2
    for h in I:
        expected = 2 if h == G.one() else (-2 if h == z else 0)
        assert _trace(W0, h, 0) == expected
    # No reference for a labelled Frobenius lift is asserted here.


@pytest.mark.slow
def test_section52_normalized_geometry_over_resolving_field(paper52_result):
    F, WD, data = paper52_result
    cs, bs = data['cover']['components'], data['cover']['branches']
    assert len(cs) == 3 and len(bs) == 2
    # The full splitting field occurs as the trivial inertia fixed field.
    context = data['context']
    J = context.inertia_subgroup().subgroup([])
    H = context.inertia_fixed_subgroup(J)

    def presentation(H):
        Q = H.quotient()
        return (Q.modulus(), frozenset((Q.image(g), Q.degree(g))
                                      for g in H.subgroup()))

    M = next(M for M in data['fields']
             if M.subgroup().context() is context
             and presentation(M.subgroup()) == presentation(H))
    assert M.is_certified()
    ds = base_change_components(
        [C.valuation_extension().valuation() for C in cs], M)
    es = lift_outgoing_branches(bs, ds)
    dv, de = reduction_degrees(ds, es)
    genera = sorted(C.genus() for C in ds
                    for _ in range(C.field_of_constants_degree()))
    e = benchmark_reference('paper_5_2')['expected']
    assert tuple(genera) == e['resolved_source_component_genera']
    assert sum(dv) == 5 and sum(de) == e['resolved_source_edges'] == 6


@pytest.mark.parametrize('name,degree', [('picard_3_8', 8), ('picard_3_9', 4)])
def test_picard_normalization_and_geometric_branches(name, degree):
    data = benchmark_input(name)
    X = data['F_X']
    F = X.extension(data['equation'], 'y')
    cs = cover_components(F.coerce_map_from(X), data['model'].valuations())
    bs = lift_outgoing_branches(data['model'].outgoing_branches(), cs)
    # The source coordinate changes use pi^degree=-3. Its radical field
    # suffices to check geometric data; the full splitting field differs
    # only by unramified roots of unity. This is not a Galois-oracle query.
    T = PolynomialRing(QQ, 'T').gen()
    L = NumberField(T**degree+3, 'pi')
    ds = base_change_components(
        [C.valuation_extension().valuation() for C in cs], L, L.valuation(3))
    es = lift_outgoing_branches(bs, ds)
    genera = sorted(C.genus() for C in ds
                    for _ in range(C.field_of_constants_degree()))
    expected = data['reference']['expected']
    assert tuple(genera) == expected['positive_component_genera']
    dv, de = reduction_degrees(ds, es)
    assert sum(dv) == (1 if name == 'picard_3_8' else 2)
    assert sum(de) == (0 if name == 'picard_3_8' else 1)
    assert F.genus() == data['reference']['genus']


def test_scaled_nonintegral_cover_and_constant_extension():
    X = FunctionField(QQ, 'x'); x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    G = GaussValuation(X._ring, QQ.valuation(5))
    values = [X.valuation((X.valuation(u), X.hom([x/5]), X.hom([5*x])))
              for u in (G, G.augmentation(X._ring.gen(), 1))]
    model = ModelOfProjectiveLine(values)
    assert model.parameter() == 5*x
    assert [v(x) for v in values] == [-1, 0]
    F = X.extension(y*y-x, 'y')
    cs = cover_components(F.coerce_map_from(X), model.valuations())
    bs = lift_outgoing_branches(model.outgoing_branches(), cs)
    assert len(cs) == 2 and [b.absolute_degree() for b in bs] == [1]
    for C, v in zip(cs, values):
        w = C.valuation_extension()
        assert w.domain() is F and w.valuation().restriction(X) == v
        assert w(F.gen()) == v(x)/2
        assert w.ramification_index()*w.residue_degree() == 2
        rho = C.residue_embedding(X)
        _, inverse = C.isomorphisms(X)
        for z in rho.domain().gens():
            assert rho(z) == C.reduce(F(v.lift(inverse(z))))
        for forward, backward in w.generator_changes()['target']:
            for z in (forward.domain().gen(), forward.domain()(x)):
                assert backward(forward(z)) == z
        z = C.function_field().gen()
        assert C.lift(z).parent() is F and C.reduce(C.lift(z)) == z
    assert len(cs[0].valuation_extension().generator_changes()['target']) >= 2
    T = PolynomialRing(QQ, 'T').gen()
    L = NumberField(T*T-5, 'pi')
    ds = base_change_components(
        [C.valuation_extension().valuation() for C in cs], L, L.valuation(5))
    es = lift_outgoing_branches(bs, ds)
    assert [C.genus() for C in ds] == [0, 0]
    assert [b.absolute_degree() for b in es] == [1]
    assert all(C.valuation_extension().restriction(F) in
               [c.valuation_extension().valuation() for c in cs] for C in ds)


def test_scaled_cover_retains_all_extensions():
    X = FunctionField(QQ, 'x'); x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    u = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    v = X.valuation((u, X.hom([x/5]), X.hom([5*x])))
    F = X.extension(y*y-x*x-5, 'y')
    cs = cover_components(F.coerce_map_from(X), [v])
    assert len(cs) == 2
    assert sum(C.reduce(F.gen()/F(x)) == 1 for C in cs) == 1
    assert sum(C.reduce(F.gen()/F(x)) == -1 for C in cs) == 1
    for C in cs:
        w = C.valuation_extension()
        assert w.valuation().restriction(X) == v
        assert w.ramification_index() == w.residue_degree() == 1
        assert sorted([w(F.gen()-F(x)), w(F.gen()+F(x))]) == [-1, 2]


@pytest.mark.parametrize('c', [2, 3, 38])
def test_constant_extension_does_not_cross_a_key_breakpoint(c):
    data = benchmark_input('paper_5_2')
    X = data['F_X']; x = X.gen(); h = x*x+14*x+11
    T = PolynomialRing(QQ, 'T').gen()
    L = NumberField(T*T-c, 'a'); F = FunctionField(L, 'x')
    for index, v in enumerate(data['model'].valuations()):
        ws = constant_extensions_of_rational_valuation(v, F)
        assert ws
        if c == 38:
            # The two root paths meet at h-value 3, then separate.
            assert len(ws) == (1 if index == 0 else 2)
            for w in ws:
                radii = sorted([w(F.gen()+7-L.gen()),
                                w(F.gen()+7+L.gen())])
                assert radii == [QQ(3)/2, v(h)-QQ(3)/2]
        for w in ws:
            assert w(F(h)) == v(h) and w(F(x+1)) == v(x+1)
            z = v.lift(v.residue_field().gen())
            assert w(F(z)) == 0
        # The public constant-base-change path also checks the total e*f.
        ds = base_change_components([v], L, L.valuation(2))
        assert sum(C.valuation_extension().ramification_index()*
                   C.valuation_extension().residue_degree() for C in ds) == 2
