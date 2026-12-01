r"""Complete fibres of type-II valuations under constant extension
=============================================================

For an arithmetic component valuation, the fibre consists of all
extensions compatible with the chosen constant-field place. These tests
check the complete fibre and its relative indices, exact embeddings,
restrictions and native residue lifts. Fractional discs and split lower
keys test the rational residue-map degree. Longer chains exercise the
exact residual factorization inside the production operation, including later reduction.

Adjoining constants to the source field gives an independent check of
the construction that extends constants first. Optional Magma tests visibly skip if its
executable or license is unavailable. Candidate field models remain
conditional even when all field arithmetic succeeds.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_valuation_extensions.py
"""

import shutil
from types import SimpleNamespace

import pytest
from sage.all import FunctionField, GaussValuation, NumberField, PolynomialRing
from sage.all import QQ, Qp

from geometry_fixtures import (
    SMALL_FIXTURES as FIXTURES, valuation_fixture,
)
from geometry_fixtures import (
    extension_fixture,
)
from wd_representations_of_curves.local_fields import LocalFieldModel, FixedFieldResult
from wd_representations_of_curves import valuation_extensions
from wd_representations_of_curves.residual_factorization import (
    MacLaneFactorization, _generators,
)
from wd_representations_of_curves.valuation_extensions import (
    extend_component_valuation, separating_family_of_valuations,
    rational_residue_extension_degree, function_field_valuation_extensions,
    _limit_data,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_public_separating_family_and_failure():
    d = valuation_fixture('split_trivial')
    source = d['source']
    family, signatures = separating_family_of_valuations(source)
    assert len(set(signatures)) == len(source)
    assert signatures == tuple(tuple(v(h) for h in family) for v in source)
    assert separating_family_of_valuations([]) == ((), ())
    assert separating_family_of_valuations(source[:1]) == ((), ((),))
    with pytest.raises(NotImplementedError, match='do not separate'):
        separating_family_of_valuations([source[0], source[0]])


@pytest.mark.parametrize('reverse', [False, True])
def test_report_max_repeated_identity_extension_stops_refining(reverse):
    # Distinct coordinate names isolate Sage's persistent valuation objects.
    X = FunctionField(QQ, 'report_max_reverse_x' if reverse else 'report_max_x')
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*(y-1)*(y-2)-5*X.gen(), 'y')
    v_K = QQ.valuation(5)
    v = X.valuation(GaussValuation(X._ring, v_K))
    source = function_field_valuation_extensions(v, F)
    assert len(source) == 3
    order = list(reversed(source)) if reverse else source
    w, = extend_component_valuation(order[0], QQ, v_K)
    family = w.restriction_certificate()['family']
    assert len(set(tuple(v(h) for h in family) for v in source)) == 3
    initial = tuple(_limit_data(v)[0]._approximation for v in source)
    for v in order[1:]:
        w, = extend_component_valuation(v, QQ, v_K)
        assert w.ramification_index() == w.residue_degree() == 1
        assert w.restriction(F) is v
    # A structural regression, not a machine-dependent timing threshold:
    # the initial keys already separate this fibre after the first call.
    assert all(_limit_data(v)[0]._approximation is a
               for v, a in zip(source, initial))


def test_separating_family_falls_back_to_current_keys(monkeypatch):
    source = valuation_fixture('split_trivial')['source']
    calls = []

    def limit_data_with_coarse_initial(v):
        limit, maps = _limit_data(v)
        current = limit._initial_approximation
        gauss = current.augmentation_chain()[-1]
        assert gauss.is_gauss_valuation()
        calls.append(v)
        return SimpleNamespace(_initial_approximation=gauss,
                               _approximation=current), maps

    # Hide the separating keys from the initial pass, retaining actual
    # valuations, current keys, coordinate maps and exact evaluations.
    monkeypatch.setattr(valuation_extensions, '_limit_data',
                        limit_data_with_coarse_initial)
    family, signatures = separating_family_of_valuations(source)
    assert len(calls) > len(source)
    assert len(set(signatures)) == len(source)
    assert signatures == tuple(tuple(v(h) for h in family) for v in source)


def test_public_rational_residue_degree():
    X, M, vX, vM = _lower_example('fractional')
    w, = extend_component_valuation(vX, M, vM)
    assert rational_residue_extension_degree(
        vX, w.valuation(), w.embedding(X)) == 2


@pytest.mark.parametrize('name', FIXTURES)
def test_complete_small_fibres_maps_and_reduction(name, small):
    d, ws = small[name]
    assert sorted((w.ramification_index(), w.residue_degree())
                  for w in ws) == d['expected']
    assert len({w.domain() for w in ws}) == 1
    for w in ws:
        E, F, M, X = w.domain(), d['F'], d['M'], d['X']
        MX = E.base_field()
        assert w.valuation().domain() is E
        assert w.restriction(F) is d['vY']
        assert w.restriction(M) is d['vM']
        assert w.restriction(X) == d['vX']
        assert w.restriction(MX) == w.valuation().restriction(MX)
        for field in (F, M, X, MX):
            m = w.embedding(field)
            assert m.domain() is field and m.codomain() is E
        fm, mm = w.embedding(F), w.embedding(M)
        y, x, a = fm(F.gen()), w.embedding(X)(X.gen()), mm(M.gen())
        assert F.polynomial().map_coefficients(w.embedding(X))(y) == 0
        assert fm(F(X.gen())) == w.embedding(MX)(MX.gen())
        for z in (F.gen(), F(X.gen()), F.gen()+1, (F.gen()+1)/(F.gen()**2+1)):
            assert w(fm(z)) == d['vY'](z)
        for z in (M.gen(), M.gen()+1, M(d['p'])):
            assert w(mm(z)) == d['vM'](z)
        assert w(w.uniformizer()) == w.value_group().gen()
        for z in _generators(w.residue_field()):
            assert w.reduce(w.lift(z)) == z
        assert w.reduce(w.uniformizer()) == 0
        assert w.reduce(E.zero()) == 0
        with pytest.raises(ValueError, match='integral'):
            w.reduce(1/w.uniformizer())
        certificate = w.restriction_certificate()
        assert set(certificate['source_fibre']) == set(d['source'])
        assert len(set(certificate['signatures'])) == len(d['source'])
        target = tuple(w(fm(h)) for h in certificate['family'])
        assert target == certificate['signatures'][certificate['index']]
        assert w.field_model() is None and w.field_verification() == 'supplied'


def test_explicit_integral_generator_changes_and_inverses(small):
    d, (w,) = small['scaled_disc']
    changes = w.generator_changes()
    assert changes['source'] and changes['target']
    for pairs in changes.values():
        for forward, inverse in pairs:
            A, B = forward.domain(), forward.codomain()
            for z in (A.gen(), A(A.base_field().gen())):
                assert inverse(forward(z)) == z
            for z in (B.gen(), B(B.base_field().gen())):
                assert forward(inverse(z)) == z
    assert w(w.embedding(d['F'])(d['F'].gen())) == -1


def test_native_limit_evaluation_beyond_initial_approximation(small):
    d, (w,) = small['wild_disc']
    x, y = w.embedding(d['X'])(d['X'].gen()), w.embedding(d['F'])(d['F'].gen())
    # The first nonzero binomial term is -x^6/8: its value is 6-3=3.
    z = y-1-x**3/2
    assert w(z) == 3
    assert w.reduce(z/8) != 0
    assert w.reduce(w.lift(w.reduce(z/8))) == w.reduce(z/8)


def test_fractional_disc_residue_map_has_degree_two():
    X, M, vX, vM = _lower_example('fractional')
    w, = extend_component_valuation(vX, M, vM)
    assert (w.ramification_index(), w.residue_degree()) == (1, 2)
    residue_coordinate = vX.lift(vX.residue_field().gen())
    image = w.reduce(w.embedding(X)(residue_coordinate))
    assert image == w.residue_field().gen()**2
    assert w(5) == 1 and w.value_group().gen() == QQ(1)/2


def test_nonlinear_lower_key_splits_into_all_extensions():
    X, M, vX, vM = _lower_example('split')
    ws = extend_component_valuation(vX, M, vM)
    assert [(w.ramification_index(), w.residue_degree()) for w in ws] == [(1, 1)]*2
    values = []
    for w in ws:
        x, a = w.embedding(X)(X.gen()), w.embedding(M)(M.gen())
        values.append(w(x+a))
        assert w(x*x+x+1) == 1
    assert sorted(values) == [0, 1]


def test_both_source_components():
    d = valuation_fixture('split_trivial')
    assert len(d['source']) == 2
    for vY in d['source']:
        w, = extend_component_valuation(vY, d['M'], d['vM'])
        assert (w.ramification_index(), w.residue_degree()) == (1, 1)
        h = d['F'].gen()-d['F'](d['X'].gen())
        assert w(w.embedding(d['F'])(h)) == vY(h)


def test_constant_fields_with_multiple_places_rejected():
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-6, 'a')
    places = QQ.valuation(5).extensions(M)
    assert len(places) == 2
    X = FunctionField(QQ, 'x')
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    for vM in places:
        with pytest.raises(ValueError, match='unique place'):
            extend_component_valuation(v, M, vM)
        Y = FunctionField(M, 'x')
        w = Y.valuation(GaussValuation(Y._ring, vM))
        with pytest.raises(ValueError, match='unique place'):
            extend_component_valuation(w, M, vM)


@pytest.mark.parametrize('name', ['constants_split', 'split_unramified',
                                  'wild_disc'])
def test_constant_extension_order_agrees(name, small):
    d, ws = small[name]
    F, M = d['F'], d['M']
    A = F.extension(M.polynomial().change_ring(F), 'a')
    repair = MacLaneFactorization()

    def compare():
        values = d['vY'].extensions(A)
        # Select the prescribed constant place by its separating probe.
        values = [v for v in values if all(
            v(h.polynomial()(A.gen())) == d['vM'](h)
            for h in d['place_probes'])]
        assert len(values) == len(ws)
        probes = (A.gen(), A(F.gen()), A(F(d['X'].gen())),
                  A(F.gen())-A.gen(), A(F.gen())+A.gen())
        for w in ws:
            ab = A.hom(w.embedding(M)(M.gen()), w.embedding(F))
            E = w.domain()
            mxA = E.base_field().hom(A(F(d['X'].gen())), M.hom(A.gen(), A))
            ba = E.hom(A(F.gen()), mxA)
            assert all(ba(ab(z)) == z for z in probes)
            assert ab(ba(E.gen())) == E.gen()
            matches = [v for v in values if all(v(z) == w(ab(z)) for z in probes)]
            assert len(matches) == 1
            assert matches[0].restriction(F) == d['vY']
    repair.run(compare)


@pytest.mark.parametrize('name', ['long_constant', 'upper_ramified',
                                  'upper_obstruction'])
def test_long_computed_chains_and_native_residue_lifts(name):
    d = extension_fixture(name)
    if name == 'long_constant':
        a, v = d['M'].gen(), d['vM']
        q = a*a+a+1
        r = q*q+2*q+4*a
        s = r*r+8*r+32*a*q
        assert [v(z) for z in (q, r, s)] == [1, 3, QQ(17)/2]
        alpha, b, c = v.reduce(a), v.reduce(q/2), v.reduce(r/8)
        assert alpha*alpha+alpha+1 == 0
        assert b*b+b+alpha == 0
        assert c*c+c+alpha*b == 0
    elif name == 'upper_ramified':
        y, v = d['F'].gen(), d['vY']
        q, r = y*y-2, (y*y-2)**2-8*y
        assert [v(z) for z in (y, q, r)] == [QQ(1)/2, QQ(7)/4, QQ(39)/8]
    ws = extend_component_valuation(d['vY'], d['M'], d['vM'])
    assert [(w.ramification_index(), w.residue_degree()) for w in ws] == d['expected']
    for w in ws:
        for z in _generators(w.residue_field()):
            assert w.reduce(w.lift(z)) == z
        assert w(w.uniformizer()) == w.value_group().gen()
        F, X = d['F'], d['X']
        if name == 'upper_obstruction':
            y = F.gen()
            q = y*y+y+1
            r = q*q+2*q+4*y
            s = r*r+8*r+32*y*q
            assert [w(w.embedding(F)(h)) for h in (q, r, s)] == [1, 3, QQ(17)/2]
            u = w.reduce(w.embedding(F)(s)/w.embedding(d['M'])(d['M'].gen())**17)
            assert u*u == w.reduce(w.embedding(X)(X.gen()))
            # The raw final inseparable residue extension is deliberately retained.
            assert w.residue_field().polynomial().degree() == 2


@pytest.mark.parametrize('certified', [False, True])
def test_field_model_verification_is_inherited(certified):
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    subgroup = object()
    result = FixedFieldResult(model, subgroup, certified, {'input': 'test'})
    X = FunctionField(QQ, 'x')
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    w, = extend_component_valuation(v, result)
    assert w.field_model() is result
    assert w.field_model().subgroup() is subgroup
    assert w.field_verification() == ('full' if certified else 'candidate')
    assert w.field_model().is_certified() is certified
    with pytest.raises(ValueError, match='already specifies'):
        extend_component_valuation(v, model, model.valuation())


def test_relative_number_field_and_specified_embedding():
    a = PolynomialRing(QQ, 'a').gen()
    K = NumberField(a*a-2, 'b')
    R = PolynomialRing(K, 'c')
    M = K.extension(R.gen()**2-5, 'c')
    vK = K.valuation(5)
    X = FunctionField(K, 'x')
    v = X.valuation(GaussValuation(X._ring, vK))
    w, = extend_component_valuation(v, M, vK.extension(M),
                                    base_embedding=M.coerce_map_from(K))
    assert (w.ramification_index(), w.residue_degree()) == (2, 1)
    assert w(w.embedding(X)(X(K.gen()))) == vK(K.gen())
    with pytest.raises(ValueError, match='embedding differs'):
        extend_component_valuation(v, M, vK.extension(M),
                                   base_embedding=K.hom(-M(K.gen()), M))
    with pytest.raises(ValueError, match='embedding differs'):
        extend_component_valuation(v, M, vK.extension(M),
                                   base_embedding=K.hom(K.gen(), K))
    with pytest.raises(NotImplementedError, match='inclusion'):
        extend_component_valuation(v, QQ, QQ.valuation(5))


@pytest.mark.parametrize('bad', ['domain', 'normalization', 'prime', 'inexact'])
def test_invalid_constant_data(bad):
    d = valuation_fixture('good_unramified')
    M, vM = d['M'], d['vM']
    if bad == 'domain':
        vM = QQ.valuation(5)
    elif bad == 'normalization':
        vM = vM.scale(2)
    elif bad == 'prime':
        vM = M.valuation(3)
    else:
        M = Qp(5)
    with pytest.raises((TypeError, ValueError)):
        extend_component_valuation(d['vY'], M, vM)


def test_classical_valuation_and_reducible_constant_extension_rejected():
    X = FunctionField(QQ, 'x')
    with pytest.raises(ValueError, match='different restrictions'):
        extend_component_valuation(X.valuation(X.gen()), QQ, QQ.valuation(5))
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-2, 'y')  # Not regular over QQ.
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(5))).extension(F)
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-2, 'a')
    with pytest.raises(ValueError, match='irreducible'):
        extend_component_valuation(v, M, M.valuation(5))


def test_explicit_magma_fallback_for_nonrational_residue():
    if not shutil.which('magma'):
        pytest.skip('optional Magma executable unavailable')
    from wd_representations_of_curves.backends.magma import factor_residual_polynomial
    def fallback(f):
        try:
            return factor_residual_polynomial(f)
        except RuntimeError as error:
            if 'Magma is unavailable' in str(error):
                pytest.skip(str(error))
            raise
    d = extension_fixture('nonrational', fallback=fallback)
    # The same problem without an explicit backend must remain unsupported.
    with pytest.raises(NotImplementedError, match='unsupported over'):
        extend_component_valuation(d['vY'], d['M'], d['vM'])
    w, = extend_component_valuation(d['vY'], d['M'], d['vM'], fallback=fallback)
    assert (w.ramification_index(), w.residue_degree()) == (1, 2)
    for z in _generators(w.residue_field()):
        assert w.reduce(w.lift(z)) == z


# -----------------------------------------------------------------------------
# Fixtures and helpers
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def small():
    result = {}
    for name in FIXTURES:
        d = valuation_fixture(name)
        result[name] = d, extend_component_valuation(d['vY'], d['M'], d['vM'])
    return result


def _lower_example(kind):
    X = FunctionField(QQ, 'x')
    x = X._ring.gen()
    a = PolynomialRing(QQ, 'a').gen()
    if kind == 'fractional':
        p, key, value, polynomial = 5, x, QQ(1)/2, a*a-5
    else:
        p, key, value, polynomial = 2, x*x+x+1, 1, a*a+a+1
    vK = QQ.valuation(p)
    vX = X.valuation(GaussValuation(X._ring, vK).augmentation(key, value))
    M = NumberField(polynomial, 'a')
    return X, M, vX, vK.extension(M)
