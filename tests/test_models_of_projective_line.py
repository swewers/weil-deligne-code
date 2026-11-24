r"""Permanent completion and outgoing branches over the original base.

These tests use native Sage valuations, without covers, auxiliary fields
or Magma. Expected vertices and closed points are specified independently.
"""

import pytest
from sage.all import (
    FunctionField, GaussValuation, NumberField, PolynomialRing, QQ, infinity,
)

from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine, component_jumps, valuation_infimum,
    valuation_on_augmentation_path, ValuationTree,
    model_from_marking, integral_model_of_polynomial,
    geometric_root_count, polynomial_valuation,
)


@pytest.fixture
def valuations():
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    g = GaussValuation(R, QQ.valuation(5))
    v1 = g.augmentation(x, QQ(1)/2)
    v2 = v1.augmentation(x*x+5, 2)
    return x, g, v1, v2


@pytest.mark.parametrize('level', [0, QQ(1)/2, 2])
def test_augmentation_path_attained_levels(valuations, level):
    x, g, v1, v2 = valuations
    upper = g.augmentation(x, 2)
    expected = g if level == 0 else g.augmentation(x, level)
    result = valuation_on_augmentation_path(upper, x, level)
    assert result <= expected and expected <= result
    assert result(x) == level


def test_augmentation_path_first_point_of_plateau(valuations):
    x, g, v1, v2 = valuations
    upper = g.augmentation(x, 2)
    # min(2*t,1) first reaches 1 at t=1/2, not at the upper endpoint.
    result = valuation_on_augmentation_path(upper, x*x+5, 1)
    assert result <= v1 and v1 <= result
    assert valuation_on_augmentation_path(upper, x+1, 0) is g
    assert valuation_on_augmentation_path(upper, x.parent()(5), 1) is g


def test_augmentation_path_compressed_higher_degree_chain(valuations):
    x, g, v1, v2 = valuations
    a = g.augmentation(x*x+2, 1)
    upper = a.augmentation(x*x+7, 2)
    assert len(upper.augmentation_chain()) == 2  # Sage omits a.
    first = valuation_on_augmentation_path(upper, x*x+2, 1)
    assert first <= a and a <= first
    interior = valuation_on_augmentation_path(upper, x*x+7, QQ(3)/2)
    expected = g.augmentation(x*x+7, QQ(3)/2)
    assert interior <= expected and expected <= interior


def test_augmentation_path_unattained_levels(valuations):
    x, g, v1, v2 = valuations
    upper = g.augmentation(x, 2)
    for f, level in ((x, -1), (x, 3), (x*x+5, 2), (5, 0)):
        with pytest.raises(ValueError, match='not attained'):
            valuation_on_augmentation_path(upper, f, level)
    with pytest.raises(ValueError, match='nonzero polynomial'):
        valuation_on_augmentation_path(upper, 0, 0)
    for level in (infinity, 0.5):
        with pytest.raises(ValueError, match='exact rational'):
            valuation_on_augmentation_path(upper, x, level)


def test_infimum_comparable_and_equivalent_inputs(valuations):
    x, g, v1, v2 = valuations
    assert valuation_infimum(g, v2) is g
    assert valuation_infimum(v2, g) is g
    assert valuation_infimum(v1, v2) is v1
    assert valuation_infimum(v2, v1) is v1
    assert valuation_infimum(v2, v2) is v2
    equivalent = g.augmentation(x+5, QQ(1)/2)
    assert valuation_infimum(v1, equivalent) is v1
    assert valuation_infimum(equivalent, v1) is equivalent


@pytest.mark.parametrize('case', ['unramified', 'ramified', 'quartic'])
def test_infimum_incomparable_higher_degree_valuations(valuations, case):
    x, g, v1, v2 = valuations
    if case == 'unramified':
        expected = g.augmentation(x*x+2, 1)
        v = g.augmentation(x*x+7, 2)
        w = g.augmentation(x*x-3, 2)
    elif case == 'ramified':
        expected = v1
        v, w = v2, v1.augmentation(x*x+10, 2)
    else:
        a = g.augmentation(x*x+2, 1)
        f = (x*x+2)**2+25*x
        expected = a.augmentation(f, 3)
        v, w = a.augmentation(f+125, 4), a.augmentation(f-125, 4)
    assert v.phi().degree() > 1 and w.phi().degree() > 1
    assert not v <= w and not w <= v
    forward, reverse = valuation_infimum(v, w), valuation_infimum(w, v)
    for result in (forward, reverse):
        assert result <= expected and expected <= result
    assert forward <= reverse and reverse <= forward
    # Change a key polynomial without changing the valuation.
    lower = v.augmentation_chain()[1]
    equivalent = lower.augmentation(v.phi()+5**6, v(v.phi()))
    assert equivalent <= v and v <= equivalent
    result = valuation_infimum(equivalent, w)
    assert result <= expected and expected <= result


@pytest.mark.parametrize('degree, upper_level, levels', [
    (2, 3, ()), (2, 4, (3,)), (2, infinity, (3,)),
    (4, 3, ()), (4, 4, (3,)), (4, 5, (4, 3)), (4, infinity, (4, 3)),
])
def test_component_jumps_wild_levels(degree, upper_level, levels):
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    g = GaussValuation(R, QQ.valuation(2))
    a = g.augmentation(x, QQ(1)/degree)
    f = x**degree+2
    upper = a.augmentation(f, upper_level)
    expected = [a.augmentation(f, s) for s in levels]
    # Root distances give level 3 in degree two and levels 3,4 in degree
    # four. Only jumps strictly below the upper endpoint are returned.
    result = component_jumps(upper)
    assert len(result) == len(expected)
    for v, w in zip(result, expected):
        assert v <= w and w <= v
    if expected:
        # A jump at the lower endpoint is retained.
        restricted = component_jumps(upper, v_0=expected[0])
        assert [v(f) for v in restricted] == [levels[0]]
    if upper_level != infinity:
        assert component_jumps(upper, v_0=upper) == []


def test_component_jumps_endpoints_and_presentations(valuations):
    x, g, v1, v2 = valuations
    assert component_jumps(g) == []
    assert component_jumps(v1) == []
    w = g.augmentation(x*x+2, 1)
    equivalent = g.augmentation(x*x+27, 1)
    for upper in (w, equivalent):
        result = component_jumps(upper)
        assert len(result) == 1
        assert result[0] <= g and g <= result[0]


def test_component_jumps_rejects_invalid_lower_endpoint(valuations):
    x, vg, _, _ = valuations
    upper = vg.augmentation(x*x+2, infinity)
    for lower in (QQ.valuation(5), upper):
        with pytest.raises(TypeError, match='finite inductive polynomial'):
            component_jumps(upper, v_0=lower)
    S = PolynomialRing(QQ, 'y')
    with pytest.raises(ValueError, match='same domain'):
        component_jumps(upper, v_0=GaussValuation(S, QQ.valuation(5)))
    with pytest.raises(ValueError, match='constant restriction'):
        component_jumps(upper, v_0=GaussValuation(x.parent(), QQ.valuation(3)))


def test_public_constructions_reject_wrong_valuation_types(valuations):
    x, g, v1, v2 = valuations
    unsupported = QQ.valuation(5)
    for operation, args in ((component_jumps, (unsupported,)),
                            (valuation_on_augmentation_path, (unsupported, x, 0)),
                            (valuation_infimum, (g, unsupported)),
                            (valuation_infimum, (unsupported, g)),
                            (ValuationTree, (unsupported,)),
                            (ValuationTree(g).insert_valuation, (unsupported,))):
        with pytest.raises(TypeError, match='inductive polynomial'):
            operation(*args)
    other_prime = GaussValuation(x.parent(), QQ.valuation(3))
    with pytest.raises(ValueError, match='constant restriction'):
        valuation_infimum(g, other_prime)
    S = PolynomialRing(QQ, 'y')
    with pytest.raises(ValueError, match='same domain'):
        valuation_infimum(g, GaussValuation(S, QQ.valuation(5)))


def test_tree_rejects_incompatible_valuations(valuations):
    x, g, v1, v2 = valuations
    tree = ValuationTree(v1)
    S = PolynomialRing(QQ, 'y')
    for v, message in ((GaussValuation(S, QQ.valuation(5)), 'same domain'),
                       (GaussValuation(x.parent(), QQ.valuation(3)),
                        'constant restriction')):
        with pytest.raises(ValueError, match=message):
            tree.insert_valuation(v)
    assert len(tree.vertices) == 1
    assert tree.vertices[tree.root].valuation is v1
    assert tree.vertices[tree.root].parent is None
    assert tree.vertices[tree.root].children == []


def test_public_constructions_require_normalized_base(valuations):
    x, g, v1, v2 = valuations
    unnormalized = GaussValuation(x.parent(), QQ.valuation(5).scale(2))
    for operation, args in ((ValuationTree, (unnormalized,)),
                            (component_jumps, (unnormalized,)),
                            (valuation_infimum, (unnormalized, unnormalized)),
                            (valuation_on_augmentation_path,
                             (unnormalized, x, 0))):
        with pytest.raises(NotImplementedError, match='normalized p-adic'):
            operation(*args)


def test_single_vertex_and_nonreduced_root(valuations):
    x, g, v1, v2 = valuations
    for v in (g, v1, g.augmentation(x-5, QQ(3)/2)):
        model = _model([v])
        assert model.valuations() == (_field(v),)
        assert model.root_valuation() is _field(v)
        assert model.check() == dict(potentially_semistable=True,
                                    root_geometrically_unique=True,
                                    centered=True, missing_valuations=())
        assert model.outgoing_branches() == ()
        completed = model.permanent_completion()
        assert completed is not model
        assert completed.valuations() == (_field(v),)
        assert completed.root_valuation() is _field(v)


def test_chain_and_equivalent_presentations(valuations):
    x, g, v1, v2 = valuations
    a = g.augmentation(x, 1)
    # Different key polynomials, the same radius-one disc.
    equivalent = g.augmentation(x+5, 1)
    b = a.augmentation(x-5, 2)
    model = _model([b, a, g, equivalent])
    assert model.valuations() == tuple(map(_field, (b, a, g)))
    assert model.root_valuation() is _field(g)
    assert model.check()['centered']
    X = model.function_field()
    branches = model.outgoing_branches()
    assert len(branches) == 2
    for v, point in branches:
        D = v.residue_field()
        polynomial = D.gen()-1 if v == X.valuation(a) else D.gen()
        assert point == D.valuation(polynomial)


@pytest.mark.parametrize('away', [False, True])
def test_branching(valuations, away):
    x, g, v1, v2 = valuations
    a = g.augmentation(x, 1) if away else g
    scale = 5 if away else 1
    children = [a.augmentation(x-scale, 2 if away else 1),
                a.augmentation(x+scale, 2 if away else 1)]
    model = _model([a]+children)
    assert model.check()['centered']
    v = model.function_field().valuation(a)
    D = v.residue_field()
    assert set(model.outgoing_branches()) == {
        (v, D.valuation(D.gen()-1)), (v, D.valuation(D.gen()+1))}


def test_missing_infimum(valuations):
    x, g, v1, v2 = valuations
    a = g.augmentation(x, 1)
    b = a.augmentation(x-5, 2)
    c = a.augmentation(x+5, 2)
    model = _model([g, b, c])
    _assert_missing(model, [a])
    assert model.check()['potentially_semistable'] is False
    completed = model.permanent_completion()
    assert isinstance(completed, ModelOfProjectiveLine)
    assert completed is not model
    assert completed.function_field() is model.function_field()
    assert completed.root_valuation() is _field(g)
    assert completed.check()['centered']
    assert model.valuations() == tuple(map(_field, (g, b, c)))
    assert model.root_valuation() is _field(g)


def test_section_five_one_positive_and_negative(valuations):
    x, g, v1, v2 = valuations
    model = _model([v1, v2])
    assert model.check()['centered']
    assert model.root_valuation() is _field(v1)
    v, point = model.outgoing_branches()[0]
    D = v.residue_field()
    assert v.reduce(model.function_field()(x*x+5)/5) == D.gen()+1
    assert point == D.valuation(D.gen()+1)
    incomplete = _model([g, v2])
    _assert_missing(incomplete, [v1])
    assert incomplete.check()['potentially_semistable'] is False
    assert incomplete.check()['root_geometrically_unique']
    with pytest.raises(ValueError, match='not potentially semistable'):
        incomplete.outgoing_branches()


def test_nonrational_outgoing_point_and_noncentered_root(valuations):
    x, g, v1, v2 = valuations
    w = g.augmentation(x*x+2, 1)
    model = _model([g, w])
    assert model.check()['centered']
    v, point = model.outgoing_branches()[0]
    D = v.residue_field()
    assert point == D.valuation(D.gen()**2+2)
    assert point.residue_field().cardinality() == 25
    uncentered = _model([w])
    _assert_missing(uncentered, [g])
    report = uncentered.check()
    assert report == dict(potentially_semistable=None,
                          root_geometrically_unique=False,
                          centered=False, missing_valuations=(_field(g),))
    assert uncentered.valuations() == (_field(w),)
    with pytest.raises(ValueError, match='more than one geometric extension'):
        uncentered.outgoing_branches()


def test_reduction_is_a_power(valuations):
    x, g, v1, v2 = valuations
    a = v1.augmentation(x*x+5, QQ(3)/2)
    model = _model([v1, a, v2])
    v, point = model.outgoing_branches()[1]
    D = v.residue_field()
    assert point == D.valuation(D.gen())
    reduced = v.reduce(model.function_field()(x*x+5)**2/125)
    assert reduced.numerator().factor()[0][1] == 2
    assert point(reduced) == 2
    assert len(model.outgoing_branches()) == 2


def test_residue_constants_and_deeper_augmentation(valuations):
    x, g, v1, v2 = valuations
    a = g.augmentation(x*x+2, QQ(1)/2)
    D = a.residue_ring()
    f = a.lift_to_key(D.gen()+1)
    b = a.augmentation(f, 2)
    model = _model([g, a, b])
    assert model.check()['centered']
    branches = model.outgoing_branches()
    assert len(branches) == 2
    av, point = branches[1]
    assert av.residue_field().constant_field().cardinality() == 25
    assert point == av.residue_field().valuation(av.residue_field().gen()+1)


def test_wild_component_jump():
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    g = GaussValuation(R, QQ.valuation(2))
    a = g.augmentation(x, QQ(1)/2)
    b = a.augmentation(x*x+2, 4)
    # Roots of x^2+2 have mutual distance v_2(2*sqrt(-2))=3/2;
    # the splitting level is v(x^2+2)=3, not the augmentation level 1.
    jump = a.augmentation(x*x+2, 3)
    model = _model([g, b])
    _assert_missing(model, [jump])
    assert model.check()['potentially_semistable'] is False
    assert _model([jump, b]).check()['centered']


def test_multiple_wild_jumps():
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    g = GaussValuation(R, QQ.valuation(2))
    a = g.augmentation(x, QQ(1)/4)
    f = x**4+2
    b = a.augmentation(f, 5)
    # The translated polygon has vertices (0,5), (1,11/4),
    # (2,3/2), (4,0), with intercepts 5,4,3.
    inner = a.augmentation(f, 4)
    root = a.augmentation(f, 3)
    model = _model([b])
    _assert_missing(model, [inner, root])
    report = model.check()
    assert report['root_geometrically_unique'] is False
    assert report['centered'] is False
    assert report['potentially_semistable'] is None
    missing = report['missing_valuations']
    assert len(missing) == 2
    for v, expected in zip(missing, (inner, root)):
        assert _same(v, _field(expected))
    with pytest.raises(ValueError, match='centeredness fails'):
        model.outgoing_branches()
    complete = model.permanent_completion()
    completed_root = complete.root_valuation()
    assert _same(completed_root, _field(root))
    assert model.valuations() == (_field(b),)
    assert model.root_valuation() is _field(b)
    assert complete.check()['centered']
    assert len(complete.outgoing_branches()) == 2


def test_check_propagates_unsupported_calculations(monkeypatch, valuations):
    from wd_representations_of_curves import models_of_projective_line as models
    x, g, v1, v2 = valuations
    model = _model([v1])

    def unsupported(upper):
        raise NotImplementedError('unsupported splitting calculation')

    monkeypatch.setattr(models, 'component_jumps', unsupported)
    with pytest.raises(NotImplementedError, match='unsupported splitting'):
        model.check()


def test_invalid_inputs(valuations):
    x, g, v1, v2 = valuations
    F = FunctionField(QQ, 'x')
    with pytest.raises(ValueError, match='nonempty'):
        ModelOfProjectiveLine([])
    for value in (QQ.valuation(5), g, g.augmentation(x, infinity)):
        with pytest.raises(NotImplementedError, match='function field over a number'):
            ModelOfProjectiveLine([value])
    S = FunctionField(QQ, 'y')
    with pytest.raises(ValueError, match='same domain'):
        ModelOfProjectiveLine([F.valuation(g),
            S.valuation(GaussValuation(S._ring, QQ.valuation(5)))])
    with pytest.raises(ValueError, match='constant restriction'):
        _model([g, GaussValuation(x.parent(), QQ.valuation(3))])
    with pytest.raises(NotImplementedError, match='normalized p-adic'):
        ModelOfProjectiveLine([F.valuation(g).scale(2)])
    with pytest.raises(ValueError, match='least element'):
        _model([g.augmentation(x, 1), g.augmentation(x-1, 1)])
    unchecked = g.augmentation(x*x, 1, check=False)
    with pytest.raises(ValueError, match='invalid finite augmentation|equivalence irreducible'):
        _model([g, unchecked])
    inverse = F.hom([1/F.gen()])
    with pytest.raises(NotImplementedError, match='uniformizer-power coordinate'):
        ModelOfProjectiveLine([F.valuation((F.valuation(v1), inverse, inverse))])


def _field(v):
    """Extend a test's polynomial presentation to its rational field."""
    return FunctionField(v.domain().base_ring(), v.domain().variable_name()).valuation(v)


def _model(values):
    """Supply the existing polynomial examples through the new field API."""
    return ModelOfProjectiveLine(list(map(_field, values)))


def _same(v, w, scaling=0):
    a, b = polynomial_valuation(v, scaling), polynomial_valuation(w, scaling)
    return a <= b and b <= a


def _assert_missing(model, expected):
    missing = model.check()['missing_valuations']
    assert len(missing) == len(expected)
    assert all(any(_same(v, _field(w)) for v in missing) for w in expected)


@pytest.mark.parametrize('case', [
    'section5_1', 'distinct', 'cluster', 'scaled', 'wild_quadratic',
    'wild_quartic', 'unramified', 'finite_terminals', 'quadratic_pairs',
    'negative_scaling',
])
def test_marked_models_independent_components(case):
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    p = 2 if case.startswith('wild') else 5
    G = GaussValuation(F._ring, QQ.valuation(p))
    scaling = 0
    if case == 'section5_1':
        f = x**6+15*x**4+75*x*x+62625
        a = G.augmentation(t, QQ(1)/2)
        expected = [a, a.augmentation(t*t+5, 2)]
    elif case == 'distinct':
        f, expected = x*(x-1)*(x-2), [G]
    elif case == 'cluster':
        f = (x-1)*(x-6)*(x-11)
        expected = [G.augmentation(t-1, 1)]
    elif case == 'scaled':
        f, scaling = (x-1)*(5*x-1)*(x-5), 1
        outer = F.valuation((F.valuation(G), F.hom([x/5]), F.hom([5*x])))
        expected = [outer, F.valuation(G)]
    elif case.startswith('wild'):
        # For x^4+2 the root differences have values 3/4 and 5/4;
        # the translated polynomial gives boundary levels 3 and 4.
        d = 2 if case == 'wild_quadratic' else 4
        f = x**d+2
        a = G.augmentation(t, QQ(1)/d)
        expected = [a.augmentation(t**d+2, level)
                    for level in ([3] if d == 2 else [3, 4])]
    elif case == 'unramified':
        f, expected = x*x+2, [G]
    elif case == 'finite_terminals':
        f, expected = x*x+1, [G]
    elif case == 'quadratic_pairs':
        f = (x*x+2)*(x*x+7)
        # One quotient child does not permit contracting an unramified orbit.
        expected = [G, G.augmentation(t*t+2, 1)]
    else:
        f = (x-5)*(x-10)
        expected = [G.augmentation(t, 1)]
    expected = [v if v.domain() is F else F.valuation(v) for v in expected]
    model, tree = model_from_marking(F, QQ.valuation(p), f, return_tree=True)
    actual = model.valuations()
    assert len(actual) == len(expected)
    assert all(any(_same(v, w, scaling) for w in actual) for v in expected)
    assert _same(model.root_valuation(), expected[0], scaling)
    assert model.function_field() is F
    assert all(v.domain() is F and v.restriction(QQ) == QQ.valuation(p)
               for v in actual)
    assert model.check()['centered']
    g, _ = integral_model_of_polynomial(F, QQ.valuation(p), f)
    assert len(tree.vertices) > len(actual)
    if case == 'finite_terminals':
        terminal_indices = [i for i, v in enumerate(tree.vertices)
                            if v.valuation != G]
        terminals = [tree.vertices[i].valuation for i in terminal_indices]
        assert len(terminals) == 2
        expected_terminals = [G.augmentation(t-2, 1), G.augmentation(t+2, 1)]
        assert all(any(v <= w and w <= v for w in terminals)
                   for v in expected_terminals)
        assert all(geometric_root_count(v, g) == 1 for v in terminals)
    if case.startswith('wild'):
        endpoints = [i for i, v in enumerate(tree.vertices)
                     if not v.valuation.is_discrete_valuation()]
        assert endpoints
        assert all(tree.vertices[i].valuation(g) == infinity for i in endpoints)
        # The final geometric leaf is retained, though its endpoint is deleted.
        assert any(not v.children and _same(F.valuation(v.valuation), expected[-1])
                   for v in model.tree().vertices)
    branches = model.outgoing_branches()
    assert len(branches) == len(expected)-1
    if branches:
        v, point = branches[0]
        if case == 'section5_1':
            reduced = v.reduce((x*x+5)/5)
        elif case == 'scaled':
            reduced = v.reduce(5*x)
        elif case == 'quadratic_pairs':
            reduced = v.reduce(x*x+2)
            assert point.residue_field().cardinality() == 25
        else:
            reduced = v.reduce((x**4+2)/8)
        assert point(reduced) > 0
    if case == 'cluster':
        v = actual[0]
        # Specializations at three distinct finite closed points.
        z = v.reduce((x-1)/5)
        D = v.residue_field()
        points = [D.valuation(z-a) for a in (0, 1, 2)]
        assert len(set(points)) == 3
        for point, root in zip(points, (1, 6, 11)):
            assert point(v.reduce((x-root)/5)) == 1
    if case == 'scaled':
        assert actual[0](x) == -1
        assert _same(actual[1], F.valuation(G), scaling)


@pytest.mark.parametrize('n', [-1, 0, 1, 3])
def test_integral_polynomial_and_transport(n):
    F = FunctionField(QQ, 'original_x')
    x, t = F.gen(), F._ring.gen()
    vK = QQ.valuation(5)
    c = QQ(5)**n
    f = (c*x-1)*(c*x-2)
    g, y = integral_model_of_polynomial(F, vK, 17*f)
    assert y == c*x and g == (t-1)*(t-2)
    assert g.parent() is F._ring and y.parent() is F
    assert 17*f == 17*g(y)
    forward, backward = F.hom(x*x/y), F.hom(y)
    assert forward.domain() is F and forward.codomain() is F
    assert backward(forward(x)) == x and forward(backward(x)) == x
    model = model_from_marking(F, vK, 17*f)
    v, = model.valuations()
    assert v.domain() is F and v(x) == -n
    assert v((x-QQ(5)/c)/(x*x+QQ(5)/c**2)) == n
    assert v.reduce(c*x) == v.residue_field().gen()
    assert model.outgoing_branches() == ()
    same = model_from_marking(F, vK, f)
    assert _same(v, same.root_valuation(), max(0, n))
    assert model.permanent_completion().valuations() == (v,)


@pytest.mark.parametrize('coefficients, expected, exponent', [
    ([1, QQ(1)/25], [1, 1], -2),
    ([17, -170, 425], [1, -2, 1], 1),
    ([0, 0, 1, -10, 25], [0, 0, 1, -2, 1], 1),
    ([QQ(1)/5, 0, 1], [5, 0, 1], 1),
    ([5, 0, 1], [5, 0, 1], 0),
    ([-25, 0, 1], [-1, 0, 1], -1),
])
@pytest.mark.parametrize('as_polynomial', [False, True])
def test_integral_polynomial_expected_models(coefficients, expected, exponent,
                                             as_polynomial):
    F = FunctionField(QQ, 'x')
    R, x = F._ring, F.gen()
    f = R(coefficients)
    if not as_polynomial:
        f = F(f)
    g, y = integral_model_of_polynomial(F, QQ.valuation(5), f)
    assert g == R(expected) and y == QQ(5)**exponent*x
    assert g.parent() is R and y.parent() is F
    assert QQ(F(f)/g(y)) != 0


@pytest.mark.parametrize('degree', [0, 1, 3])
@pytest.mark.parametrize('coefficient', [QQ(1)/25, 17])
def test_integral_polynomial_monomials(degree, coefficient):
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    g, y = integral_model_of_polynomial(F, QQ.valuation(5), coefficient*x**degree)
    assert g == t**degree and y == x
    assert g.parent() is F._ring and y.parent() is F
    assert coefficient*x**degree == coefficient*g(y)


def test_integral_polynomial_invalid_inputs():
    F = FunctionField(QQ, 'x')
    for f, message in ((F(0), 'nonzero'), (1/F.gen(), 'polynomial')):
        with pytest.raises(ValueError, match=message):
            integral_model_of_polynomial(F, QQ.valuation(5), f)


def test_scaled_original_objects_and_residue_maps():
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    G = GaussValuation(F._ring, QQ.valuation(5))
    outer = F.valuation((F.valuation(G), F.hom([x/5]), F.hom([5*x])))
    inner = F.valuation((F.valuation(G.augmentation(t, 1)),
                         F.hom([x/5]), F.hom([5*x])))
    model = ModelOfProjectiveLine([outer, inner])
    assert model.valuations() == (outer, inner)
    assert model.outgoing_branches() == (
        (outer, outer.residue_field().valuation(outer.reduce(5*x))),)
    # Equivalent key polynomials in the same coordinate.
    alternate = F.valuation((F.valuation(G.augmentation(t+5, 1)),
                             F.hom([x/5]), F.hom([5*x])))
    assert ModelOfProjectiveLine([inner, alternate]).valuations() == (inner,)
    selected = ModelOfProjectiveLine([inner])
    assert selected.root_valuation() is inner


@pytest.mark.parametrize('construction', ['list', 'tree'])
def test_retained_tree_distinguishes_components_and_auxiliary_infima(construction):
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    vg = GaussValuation(F._ring, QQ.valuation(5))
    middle = vg.augmentation(x, 1)
    left = middle.augmentation(x-5, 2)
    right = middle.augmentation(x+5, 2)
    values = tuple(F.valuation(v) for v in (right, vg, left))
    if construction == 'list':
        model = ModelOfProjectiveLine(values)
    else:
        source = ValuationTree(vg)
        selected = [source.insert_valuation(v) for v in (right, vg, left)]
        model = ModelOfProjectiveLine.from_tree(
            F, source, component_vertices=selected)
    tree = model.tree()
    components = model.component_vertices()
    assert len(tree.vertices) == 4 and len(components) == 3
    for i, expected in zip(components, (right, vg, left)):
        assert tree.vertices[i].valuation == expected
    auxiliary, = set(range(4))-set(components)
    actual = tree.vertices[auxiliary].valuation
    assert actual <= middle and middle <= actual
    assert tree.vertices[auxiliary].parent == tree.root
    assert set(tree.vertices[auxiliary].children) == {components[0], components[2]}
    assert model.valuations() == values
    missing, = model.check()['missing_valuations']
    assert _same(missing, F.valuation(middle))
    completed = model.permanent_completion()
    assert completed.valuations()[:3] == values
    assert all(v is w for v, w in zip(completed.valuations(), values))
    assert completed.component_vertices() == components+(auxiliary,)
    assert completed.check()['centered']
    assert model.component_vertices() == components
    assert len(model.valuations()) == 3


@pytest.mark.parametrize('reverse', [False, True])
def test_subtree_preserves_branching_and_selected_vertices(reverse):
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    vg = GaussValuation(F._ring, QQ.valuation(5))
    tree = ValuationTree(vg)
    left = tree.insert_valuation(vg.augmentation(x-5, 2))
    right = tree.insert_valuation(vg.augmentation(x+5, 2))
    middle = tree.vertices[left].parent
    terminal = tree.insert_valuation(vg.augmentation(x-5, infinity))

    selected = [left, right, left] if reverse else [right, left, right]
    small, mapping = tree.subtree(iter(selected))
    assert set(mapping) == {left, right}
    assert tree.root not in mapping and terminal not in mapping
    assert middle not in mapping
    assert len(small.vertices) == 3
    root = small.vertices[small.root].valuation
    expected = vg.augmentation(x, 1)
    assert root <= expected and expected <= root
    assert small.vertices[mapping[left]].parent == small.root
    assert small.vertices[mapping[right]].parent == small.root
    assert set(small.vertices[small.root].children) == set(mapping.values())
    for i in (left, right):
        assert small.vertices[mapping[i]].valuation is tree.vertices[i].valuation
    with pytest.raises(ValueError, match='least element'):
        ModelOfProjectiveLine.from_tree(F, tree,
                                       component_vertices=[left, right])
    model = ModelOfProjectiveLine.from_tree(
        F, tree, component_vertices=[right, middle, left])
    model_right, model_middle, model_left = model.component_vertices()
    model_tree = model.tree()
    for i, old in zip(model.component_vertices(), (right, middle, left)):
        actual = model_tree.vertices[i].valuation
        original = tree.vertices[old].valuation
        assert actual <= original and original <= actual
    assert model_tree.root == model_middle
    assert set(model_tree.vertices[model_middle].children) == {
        model_right, model_left}
    assert model.check()['centered']
    assert len(model.outgoing_branches()) == 2
    # Mutable records and child lists are independently owned.
    copied = model.tree()
    copied.vertices[copied.root].children.clear()
    tree.vertices[middle].children.clear()
    tree.vertices[left].parent = None
    assert len(model.tree().vertices[model.tree().root].children) == 2
    assert model.tree().vertices[model_left].parent == model_middle
    assert small.vertices[mapping[left]].parent == small.root
    assert len(model.outgoing_branches()) == 2


@pytest.mark.parametrize('selection, size', [
    (('first',), 1), (('first', 'middle'), 2), (('first', 'second'), 3)])
def test_subtree_with_infinite_first_vertex(selection, size):
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    vg = GaussValuation(R, QQ.valuation(5))
    tree = ValuationTree(vg)
    lower = tree.insert_valuation(vg.augmentation(x, 1))
    expected = vg.augmentation(x, 2)
    middle = tree.insert_valuation(expected)
    first = tree.insert_valuation(vg.augmentation(x, infinity))
    second = tree.insert_valuation(vg.augmentation(x-25, infinity))
    vertices = dict(first=first, middle=middle, second=second)
    selected = [vertices[name] for name in selection]
    small, mapping = tree.subtree(selected)
    assert len(small.vertices) == size
    assert set(mapping) == set(selected)
    assert lower not in mapping and tree.root not in mapping
    for old, new in mapping.items():
        actual = small.vertices[new].valuation
        original = tree.vertices[old].valuation
        assert actual <= original and original <= actual
    if size == 1:
        assert small.root == mapping[first]
        assert small.vertices[small.root].valuation(x) == infinity
        assert small.vertices[small.root].children == []
    else:
        root = small.vertices[small.root].valuation
        assert root <= expected and expected <= root
        assert small.vertices[mapping[first]].parent == small.root
        assert len(small.vertices[small.root].children) == size-1
    assert small.vertices[small.root].parent is None
    assert tree.vertices[tree.root].valuation is vg
    assert len(tree.vertices) == 5


@pytest.mark.parametrize('n', [-1, 0, 2])
def test_tree_construction_retains_parameter(monkeypatch, n):
    import wd_representations_of_curves.models_of_projective_line as module
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    c = QQ(5)**n
    vg = GaussValuation(F._ring, QQ.valuation(5))
    tree = ValuationTree(vg)
    child = tree.insert_valuation(vg.augmentation(t, 1))
    y = c*x

    def unexpected(*args, **kwds):
        raise AssertionError('field valuations must not be unpacked again')

    monkeypatch.setattr(module, '_inductive_presentation', unexpected)
    model = ModelOfProjectiveLine.from_tree(F, tree, y=y)
    assert model.parameter() is y
    assert [v(x) for v in model.valuations()] == [-n, 1-n]
    assert model.component_vertices() == (tree.root, child)
    assert model.check()['centered']
    root, point = model.outgoing_branches()[0]
    assert root is model.root_valuation()
    assert point(root.reduce(c*x)) == 1
    completed = model.permanent_completion()
    assert completed is not model
    assert completed.parameter() is y
    assert all(v is w for v, w in zip(completed.valuations(), model.valuations()))
    assert completed.outgoing_branches() == model.outgoing_branches()


@pytest.mark.parametrize('n', [-1, 0, 1])
def test_common_coordinate_is_retained(monkeypatch, n):
    import wd_representations_of_curves.models_of_projective_line as module
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    vg = GaussValuation(F._ring, QQ.valuation(5))
    c = QQ(5)**n
    forward, backward = F.hom([x/c]), F.hom([c*x])
    polynomials = (vg, vg.augmentation(t, 1), vg.augmentation(t, 2))
    outer, middle, inner = [
        F.valuation((F.valuation(v), forward, backward)) if n else F.valuation(v)
        for v in polynomials]
    values = (inner, outer, middle)
    model = ModelOfProjectiveLine(values)
    tree = model.tree()
    levels = [tree.vertices[i].valuation(t) for i in model.component_vertices()]
    assert levels == [2, 0, 1]
    assert model.parameter() == c*x
    assert [tree.vertices[i].valuation for i in model.component_vertices()] == [
        polynomials[2], polynomials[0], polynomials[1]]

    def unexpected(*args, **kwds):
        raise AssertionError('the common presentation is already retained')

    monkeypatch.setattr(module, '_inductive_presentation', unexpected)
    assert model.valuations() == values
    assert model.check()['centered']
    expected = {(outer, outer.residue_field().valuation(outer.reduce(c*x))),
                (middle, middle.residue_field().valuation(middle.reduce(c*x/5)))}
    assert set(model.outgoing_branches()) == expected
    completed = model.permanent_completion()
    assert completed.parameter() == c*x
    assert all(v is w for v, w in zip(completed.valuations(), values))
    assert set(completed.outgoing_branches()) == expected


@pytest.mark.parametrize('n', [-1, 1])
def test_list_constructor_requires_a_common_coordinate(n):
    F = FunctionField(QQ, 'x')
    x = F.gen()
    vg = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    c = QQ(5)**n
    scaled = F.valuation((vg, F.hom([x/c]), F.hom([c*x])))
    with pytest.raises(ValueError, match='common polynomial coordinate'):
        ModelOfProjectiveLine([vg, scaled])


def test_marking_passes_tree_without_unpacking_field_valuations(monkeypatch):
    import wd_representations_of_curves.models_of_projective_line as module
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    vg = GaussValuation(F._ring, QQ.valuation(5))

    def unexpected(*args, **kwds):
        raise AssertionError('the marking construction already has its tree')

    f = x**6+15*x**4+75*x*x+62625
    with monkeypatch.context() as patch:
        patch.setattr(module, '_inductive_presentation', unexpected)
        model, search = model_from_marking(F, QQ.valuation(5), f,
                                          return_tree=True)
    a = vg.augmentation(t, QQ(1)/2)
    b = a.augmentation(t*t+5, 2)
    assert len(model.valuations()) == 2
    assert all(_same(v, F.valuation(w))
               for v, w in zip(model.valuations(), (a, b)))
    tree = model.tree()
    assert len(tree.vertices) == 2
    assert tree.vertices[tree.root].valuation == a
    assert all(v.valuation.is_discrete_valuation() for v in tree.vertices)
    assert search.vertices[search.root].valuation == vg
    assert len(search.vertices) > len(tree.vertices)
    search.vertices.clear()
    assert model.check()['centered']
    assert len(model.outgoing_branches()) == 1


def test_from_tree_rejects_invalid_presentation_data():
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    vg = GaussValuation(F._ring, QQ.valuation(5))
    tree = ValuationTree(vg)
    for indices, message in (([], 'nonempty'), ([-1], 'out of range'),
                             ([1], 'out of range'), ([QQ(1)/2], 'integers')):
        with pytest.raises(ValueError, match=message):
            ModelOfProjectiveLine.from_tree(F, tree, component_vertices=indices)
    with pytest.raises(ValueError, match='polynomial ring'):
        ModelOfProjectiveLine.from_tree(FunctionField(QQ, 'z'), tree)
    for y in (FunctionField(QQ, 'z').gen(), t, 5):
        with pytest.raises(ValueError, match='y must belong to F'):
            ModelOfProjectiveLine.from_tree(F, tree, y=y)
    for y in (F(0), F(1), 1/x, x+1, x*x, 2*x, -5*x):
        with pytest.raises(ValueError, match='y must have the form'):
            ModelOfProjectiveLine.from_tree(F, tree, y=y)
    tree.insert_valuation(vg.augmentation(t, infinity))
    with pytest.raises(TypeError, match='finite inductive'):
        ModelOfProjectiveLine.from_tree(F, tree)


def test_infinite_paths_and_infima(valuations):
    t, G, _, _ = valuations
    a = G.augmentation(t*t+2, infinity)
    b = G.augmentation(t*t+7, infinity)
    expected = G.augmentation(t*t+2, 1)
    for v in (valuation_infimum(a, b), valuation_infimum(b, a),
              valuation_on_augmentation_path(a, t*t+2, 1)):
        assert v <= expected and expected <= v
    assert valuation_infimum(a, a) is a
    assert component_jumps(a) == [G]
    assert component_jumps(G.augmentation(t, infinity)) == []
    assert component_jumps(a, v_0=expected) == []
    with pytest.raises(ValueError, match='v_0 must lie below v_1'):
        component_jumps(expected, v_0=G.augmentation(t*t+7, 2))


@pytest.mark.parametrize('reverse', [False, True])
def test_tree_comparable_endpoints_and_stable_indices(valuations, reverse):
    t, G, _, _ = valuations
    a, b = G.augmentation(t*t+2, infinity), G.augmentation(t*t+7, infinity)
    tree = ValuationTree(G)
    first, second = (b, a) if reverse else (a, b)
    i = tree.insert_valuation(first)
    j = tree.insert_valuation(second)
    root = G.augmentation(t*t+2, 1)
    k = tree.insert_valuation(root)
    assert tree.vertices[i].parent == tree.vertices[j].parent == k
    assert tree.vertices[k].parent == tree.root
    assert tree.vertices[i].valuation is first
    assert tree.vertices[j].valuation is second
    assert len(tree.vertices) == 4
    assert tree.insert_valuation(root) == k
    assert tree.permanent_completion() == ()
    assert tree.complete_path(0, i) == ()
    with pytest.raises(ValueError, match='v_0 must lie below v_1'):
        tree.complete_path(k, 0)


@pytest.mark.parametrize('leaf_level', [3, infinity])
@pytest.mark.parametrize('order', [
    ('a0', 'a25', 'b', 'a', 'r', 'outside', 'vg'),
    ('a0', 'a', 'a25', 'r', 'b', 'vg', 'outside'),
    ('vg', 'a0', 'b', 'a25', 'a', 'r', 'outside'),
])
def test_tree_insertion_preserves_expected_incidence(order, leaf_level):
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    vg = GaussValuation(R, QQ.valuation(5))
    values = dict(vg=vg, r=vg.augmentation(x, 1), a=vg.augmentation(x, 2),
                  a0=vg.augmentation(x, leaf_level),
                  a25=vg.augmentation(x-25, leaf_level),
                  b=vg.augmentation(x-5, 2),
                  outside=vg.augmentation(x-1, 1))
    # Root distances 2, 1 and 0 determine the three branching vertices.
    parents = dict(vg=None, r='vg', a='r', a0='a', a25='a', b='r',
                   outside='vg')
    tree = ValuationTree(values[order[0]])
    indices = {order[0]: tree.root}
    for name in order[1:]:
        stored = [vertex.valuation for vertex in tree.vertices]
        indices[name] = tree.insert_valuation(values[name])
        assert all(tree.vertices[i].valuation is v for i, v in enumerate(stored))
    assert len(tree.vertices) == 7
    assert tree.root == indices['vg']
    for name, parent in parents.items():
        vertex = tree.vertices[indices[name]]
        assert vertex.parent == (None if parent is None else indices[parent])
        assert set(vertex.children) == {
            indices[child] for child, p in parents.items() if p == name}
        assert vertex.valuation <= values[name] <= vertex.valuation


@pytest.mark.parametrize('leaf_level', [7, infinity])
@pytest.mark.parametrize('incremental', [False, True])
def test_completion_of_leaves_with_shared_wild_jumps(leaf_level, incremental):
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    vg = GaussValuation(R, QQ.valuation(2))
    a = vg.augmentation(x, QQ(1)/4)
    f = x**4+2
    tree = ValuationTree(a.augmentation(f, 5))
    old_root = tree.root
    left = tree.insert_valuation(a.augmentation(f+32, leaf_level))
    right = tree.insert_valuation(a.augmentation(f-32, leaf_level))
    stored = [vertex.valuation for vertex in tree.vertices]
    assert len(stored) == 4
    indices = iter((left, right)) if incremental else None
    added = tree.permanent_completion(indices)
    # Both Eisenstein quartics have the splitting levels 3 and 4.
    assert len(added) == 2
    assert {tree.vertices[i].valuation(f) for i in added} == {3, 4}
    assert all(tree.vertices[i].valuation is v for i, v in enumerate(stored))
    root = tree.vertices[tree.root].valuation
    expected = a.augmentation(f, 3)
    assert root <= expected <= root
    parent = tree.vertices[old_root].parent
    assert tree.vertices[parent].valuation(f) == 4
    assert tree.vertices[parent].parent == tree.root
    assert {i for i, vertex in enumerate(tree.vertices)
            if not vertex.children} == {left, right}
    assert tree.permanent_completion() == ()


@pytest.mark.parametrize('degree', [3, 5])
def test_limit_approximations_capture_wild_splitting(degree):
    F = FunctionField(QQ, 'x')
    x, t = F.gen(), F._ring.gen()
    v_K = QQ.valuation(2)
    f = x**degree+x**(degree-1)+2
    g = F._ring(f)
    vg = GaussValuation(F._ring, v_K)
    a = vg.augmentation(t, QQ(1)/(degree-1))
    assert geometric_root_count(a, g) == degree-1

    # There is one unit root and d-1 roots of value 1/(d-1).
    # In degree 3 the latter two roots have mutual distance 1;
    # in degree 5 all six distances between the latter four roots are 1/3.
    # Thus the splitting levels are 2 and 4/3, respectively.
    if degree == 3:
        phi, level = t*t+2*t-2, QQ(2)
    else:
        phi, level = t**4+2*t+2, QQ(4)/3
    jump = a.augmentation(phi, level)
    expected = (F.valuation(vg), F.valuation(jump))

    # Calling twice also exercises reuse of Sage's refined limit valuations.
    for _ in range(2):
        model, tree = model_from_marking(F, v_K, f, return_tree=True)
        assert len(model.valuations()) == 2
        assert all(_same(v, w) for v, w in zip(model.valuations(), expected))
        assert model.check()['centered']
        assert len(tree.vertices) == 4  # Gauss, the jump and two endpoints.
        leaves = [vertex.valuation for vertex in tree.vertices
                  if not vertex.children]
        assert len(leaves) == 2
        assert all(v.is_discrete_valuation() for v in leaves)
        assert all(geometric_root_count(v, g) == 1 for v in leaves)
        # The unramified and ramified roots give linear and higher-degree
        # approximants; the latter must lie strictly above the splitting jump.
        assert sorted(v.phi().degree() for v in leaves) == [1, degree-1]
        upper = next(v for v in leaves if v.phi().degree() > 1)
        assert jump <= upper and not upper <= jump
        assert tree.permanent_completion() == ()
        v, point = model.outgoing_branches()[0]
        assert _same(v, expected[0])
        assert point == v.residue_field().valuation(v.reduce(x))


def test_geometric_root_count_rational_and_unramified_discs(valuations):
    t, vg, _, _ = valuations
    assert geometric_root_count(vg.augmentation(t+2, 1), t*t+1) == 1
    assert geometric_root_count(vg.augmentation(t-1, 1),
                                (t-1)*(t-6)*(t-11)) == 3
    v = vg.augmentation(t*t+2, 1)
    # Two conjugate discs above the distinct roots of t^2+2 modulo 5.
    assert geometric_root_count(v, QQ(2)/5*(t*t+2)) == 1
    assert geometric_root_count(v, (t*t+2)*(t*t+7)/25) == 2
    assert geometric_root_count(v, t*(t-1)) == 0


@pytest.mark.parametrize('scalar', [1, 5, QQ(2)/25])
@pytest.mark.parametrize('roots, center, radius, expected', [
    ([2, 7, 3, 4, 6], 2, 1, 2),
    ([0, 1], 2, 1, 0),
    ([5, 25], 0, 3, 0),
    ([0, 5, 25], 0, 3, 1),
    ([QQ(1)/5, 2, 7], 2, 1, 2),
    ([QQ(1)/5], 0, 0, 0),
])
def test_geometric_root_count_arbitrary_squarefree_polynomials(
        valuations, scalar, roots, center, radius, expected):
    t, vg, _, _ = valuations
    v = vg if radius == 0 else vg.augmentation(t-center, radius)
    g = t.parent()(scalar)
    for root in roots:
        g *= t-root
    # Count the displayed roots in v_5(t-center) >= radius, including boundary.
    assert geometric_root_count(v, g) == expected


@pytest.mark.parametrize('level, expected', [
    (2, 4), (3, 4), (QQ(7)/2, 2), (4, 2), (5, 1),
])
def test_geometric_root_count_wild_discs(level, expected):
    R = PolynomialRing(QQ, 'x')
    x = R.gen()
    vg = GaussValuation(R, QQ.valuation(2))
    phi = x**4+2
    v = vg.augmentation(x, QQ(1)/4).augmentation(phi, level)
    # Root differences have values 3/4 (twice) and 5/4 (once).
    # The closed discs split just above polynomial-value levels 3 and 4.
    assert geometric_root_count(v, QQ(3)/2*phi) == expected
    assert geometric_root_count(v, x+1) == 0


def test_geometric_root_count_constants_and_invalid_inputs(valuations):
    t, vg, _, _ = valuations
    for constant in (1, 5, QQ(1)/5):
        assert geometric_root_count(vg, t.parent()(constant)) == 0
    for bad in (t.parent()(0), t*t):
        with pytest.raises(ValueError, match='squarefree'):
            geometric_root_count(vg, bad)
    with pytest.raises(ValueError, match='domain'):
        geometric_root_count(vg, PolynomialRing(QQ, 'z').gen())
    with pytest.raises(TypeError, match='finite inductive polynomial'):
        geometric_root_count(vg.augmentation(t, infinity), t*(t-1))


def test_marking_rejects_empty_approximating_discs(monkeypatch):
    from wd_representations_of_curves import models_of_projective_line as models
    F = FunctionField(QQ, 'x')
    monkeypatch.setattr(models, 'geometric_root_count', lambda v, g: 0)
    with pytest.raises(AssertionError, match='bug in model_from_marking.*no root'):
        models.model_from_marking(F, QQ.valuation(5), F.gen()**2+1)


def test_invalid_markings_and_coordinate_presentations():
    from sage.all import GF, ZZ
    F = FunctionField(QQ, 'x')
    x, vK = F.gen(), QQ.valuation(5)
    for bad, message in ((x*x, 'squarefree'), ((5*x-1)**2, 'squarefree'),
                         (x-1, 'degree'), (F(5), 'degree'),
                         (F(0), 'nonzero'), (1/(x*x+1), 'polynomial')):
        with pytest.raises(ValueError, match=message):
            model_from_marking(F, vK, bad)
    H = FunctionField(QQ, 'z')
    with pytest.raises(ValueError, match='specified field'):
        integral_model_of_polynomial(F, vK, H.gen()**2+1)
    with pytest.raises(ValueError, match='wrong domain'):
        integral_model_of_polynomial(F, ZZ.valuation(5), x*x+1)
    with pytest.raises(NotImplementedError, match='normalized p-adic'):
        integral_model_of_polynomial(F, vK.scale(2), x*x+1)
    with pytest.raises(NotImplementedError, match='function field over a number'):
        integral_model_of_polynomial(FunctionField(GF(5), 'z'), vK, x*x+1)
    G = GaussValuation(F._ring, vK)
    v = F.valuation(G)
    with pytest.raises(ValueError, match='exact integer'):
        polynomial_valuation(v, 0.5)
    with pytest.raises(NotImplementedError, match='at least'):
        polynomial_valuation(v, -1)


@pytest.fixture(params=['ramified', 'unramified', 'wild', 'relative'])
def number_field_base(request):
    t = PolynomialRing(QQ, 't').gen()
    case = request.param
    p = 2 if case == 'wild' else 5
    if case == 'relative':
        B = NumberField(t*t-2, 'b')
        u = PolynomialRing(B, 'u').gen()
        K = B.extension(u*u-5, 'a')
    else:
        K = NumberField(t*t-(5 if case == 'ramified' else 2), 'a')
    vK = K.valuation(p)
    s = QQ(1) if case == 'unramified' else QQ(1)/2
    q = 25 if case in ('unramified', 'relative') else p
    assert vK(vK.uniformizer()) == s
    assert vK.residue_field().cardinality() == q
    return K, vK, s, q


@pytest.mark.parametrize('n', [-1, 0, 1, 2])
def test_number_field_integral_scaling(number_field_base, n):
    K, vK, s, _ = number_field_base
    pi = vK.uniformizer()
    F = FunctionField(K, 'x')
    x, t = F.gen(), F._ring.gen()
    c = pi**n
    f = c*x*(c*x-1)
    g, y = integral_model_of_polynomial(F, vK, f)
    # The two roots specialize to 0 and 1 in the coordinate pi^n*x.
    assert y == c*x and g == t*(t-1)
    assert g.parent() is F._ring and y.parent() is F
    assert g(y) == f
    forward, backward = F.hom(x*x/y), F.hom(y)
    assert backward(forward(x)) == x and forward(backward(x)) == x
    model = model_from_marking(F=F, v_K=vK, f=f)
    assert model.parameter() == y
    v, = model.valuations()
    assert v.restriction(K) == vK and v(x) == -n*s
    assert v.reduce(c*x) == v.residue_field().gen()
    assert model.check()['centered']
    assert model.outgoing_branches() == ()
    assert model.permanent_completion().valuations() == (v,)


def test_number_field_scaled_branches(number_field_base):
    K, vK, s, q = number_field_base
    pi = vK.uniformizer()
    F = FunctionField(K, 'x')
    x = F.gen()
    vg = F.valuation(GaussValuation(F._ring, vK))
    outer = F.valuation((vg, F.hom([x/pi]), F.hom([pi*x])))
    # The root 1/pi lies outside the Gauss disc; 1 and pi separate on it.
    model = model_from_marking(F, vK, (x-1)*(pi*x-1)*(x-pi))
    assert len(model.valuations()) == 2
    assert _same(model.root_valuation(), outer, scaling=1)
    assert any(_same(v, vg, scaling=1) for v in model.valuations())
    assert [v(x) for v in model.valuations()] == [-s, 0]
    v, point = model.outgoing_branches()[0]
    assert len(model.outgoing_branches()) == 1
    assert v is model.root_valuation() and v.restriction(K) == vK
    assert point(v.reduce(pi*x)) == 1
    assert point.residue_field().cardinality() == q
    assert model.check()['centered']


def test_number_field_completion_and_infimum(number_field_base):
    K, vK, s, q = number_field_base
    pi = vK.uniformizer()
    F = FunctionField(K, 'x')
    x, t = F.gen(), F._ring.gen()
    vg = GaussValuation(F._ring, vK)
    middle = vg.augmentation(t, s)
    left = middle.augmentation(t, 2*s)
    right = middle.augmentation(t-pi, 2*s)
    infimum = valuation_infimum(left, right)
    assert infimum <= middle and middle <= infimum
    model = ModelOfProjectiveLine([F.valuation(v) for v in (vg, left, right)])
    missing, = model.check()['missing_valuations']
    assert _same(missing, F.valuation(middle))
    completed = model.permanent_completion()
    assert len(completed.valuations()) == 4 and len(model.valuations()) == 3
    assert completed.check()['centered']
    branches = completed.outgoing_branches()
    assert len(branches) == 3
    inner = [point for v, point in branches if _same(v, F.valuation(middle))]
    assert len(inner) == 2
    z = F.valuation(middle).reduce(x/pi)
    assert sorted(point(z) for point in inner) == [0, 1]
    assert sorted(point(z-1) for point in inner) == [0, 1]
    assert all(point.residue_field().cardinality() == q for _, point in branches)


@pytest.mark.parametrize('n', [-1, 1])
def test_completion_adds_components_in_retained_parameter(number_field_base, n):
    K, v_K, s, _ = number_field_base
    pi = v_K.uniformizer()
    F = FunctionField(K, 'x')
    x, t = F.gen(), F._ring.gen()
    y = pi**n*x
    vg = GaussValuation(F._ring, v_K)
    tree = ValuationTree(vg)
    left = tree.insert_valuation(vg.augmentation(t, 2*s))
    right = tree.insert_valuation(vg.augmentation(t-pi, 2*s))
    model = ModelOfProjectiveLine.from_tree(
        F, tree, component_vertices=[tree.root, left, right], y=y)
    middle, = model.check()['missing_valuations']
    assert middle(y) == s and middle(x) == (1-n)*s
    completed = model.permanent_completion()
    assert completed.parameter() is y and model.parameter() is y
    assert len(completed.valuations()) == 4 and len(model.valuations()) == 3
    assert all(v is w for v, w in zip(model.valuations(),
                                     completed.valuations()))
    assert completed.check()['centered']
    root = completed.root_valuation()
    z = middle.reduce(y/pi)
    expected = {
        (root, root.residue_field().valuation(root.reduce(y))),
        (middle, middle.residue_field().valuation(z)),
        (middle, middle.residue_field().valuation(z-1)),
    }
    assert set(completed.outgoing_branches()) == expected


@pytest.mark.parametrize('degree', [2, 4])
def test_number_field_wild_terminal_paths(degree):
    t = PolynomialRing(QQ, 't').gen()
    K = NumberField(t*t-2, 'a')
    vK, pi = K.valuation(2), K.gen()
    F = FunctionField(K, 'x')
    x, t = F.gen(), F._ring.gen()
    f = x**degree+pi
    model, tree = model_from_marking(F, vK, f, return_tree=True)
    vg = GaussValuation(F._ring, vK)
    a = vg.augmentation(t, QQ(1)/(2*degree))
    # Roots have value 1/(2d). For d=2 their difference has value 5/4;
    # for d=4 the difference values are 5/8 and 9/8. The corresponding
    # polynomial-value boundaries are 5/2, and 5/2 followed by 7/2.
    levels = [QQ(5)/2] if degree == 2 else [QQ(5)/2, QQ(7)/2]
    expected = [F.valuation(a.augmentation(t**degree+pi, level))
                for level in levels]
    assert len(model.valuations()) == len(expected)
    assert all(_same(v, w) for v, w in zip(model.valuations(), expected))
    assert any(not v.valuation.is_discrete_valuation()
               for v in tree.vertices)
    assert model.check()['centered']
    branches = model.outgoing_branches()
    assert len(branches) == len(expected)-1
    for v, point in branches:
        assert point(v.reduce(f/pi**5)) > 0


def test_number_field_finite_terminals():
    t = PolynomialRing(QQ, 't').gen()
    K = NumberField(t*t-2, 'a')
    vK = K.valuation(5)
    F = FunctionField(K, 'x')
    # The two simple roots modulo 5 lift and are already separated by Gauss.
    model, tree = model_from_marking(F, vK, F.gen()**2+1, return_tree=True)
    assert model.valuations() == (F.valuation(GaussValuation(F._ring, vK)),)
    vg = GaussValuation(F._ring, vK)
    terminals = [v.valuation for v in tree.vertices if v.valuation != vg]
    assert len(terminals) == 2
    t = F._ring.gen()
    expected = [vg.augmentation(t-2, 1), vg.augmentation(t+2, 1)]
    assert all(any(v <= w and w <= v for w in terminals) for v in expected)
    assert all(geometric_root_count(v, t*t+1) == 1 for v in terminals)


def test_number_field_unique_place_required():
    t = PolynomialRing(QQ, 't').gen()
    K = NumberField(t*t-6, 'a')
    places = QQ.valuation(5).extensions(K)
    assert len(places) == 2
    F = FunctionField(K, 'x')
    for vK in places:
        with pytest.raises(ValueError, match='unique place above p'):
            model_from_marking(F, vK, F.gen()*(F.gen()-1))
        vg = GaussValuation(F._ring, vK)
        with pytest.raises(ValueError, match='unique place above p'):
            ModelOfProjectiveLine([F.valuation(vg)])
        with pytest.raises(ValueError, match='unique place above p'):
            component_jumps(vg)
    K = NumberField(t*t-5, 'b')
    F = FunctionField(K, 'y')
    with pytest.raises(ValueError, match='wrong domain'):
        model_from_marking(F, QQ.valuation(5), F.gen()*(F.gen()-1))
