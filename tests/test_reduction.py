r"""Arithmetic components under normalized constant base change
============================================================

The components of a normalized reduced special fibre correspond to all
compatible extensions of its supplied type-II valuations. Distinct
source restrictions have disjoint fibres, whereas repetitions of the
same valuation do not define additional components. The residue field
has a specified embedding of the arithmetic base field, whose image
can be smaller than the full constant field.

These tests exercise the consolidated service on the arithmetic fixtures,
retain the exact valuation-extension objects, and compare direct and successive
constant extensions. For unramified enlargement of a ramified field,
both splitting and nonsplitting examples are included, with residue
maps compared through their explicit coordinate isomorphisms. No
MCLF import, genus calculation, or point count is used. The optional
nonrational fixture selects Magma explicitly.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_reduction.py
"""

import shutil

import pytest
from sage.all import FunctionField, GaussValuation, NumberField, PolynomialRing
from sage.all import QQ

from geometry_fixtures import (
    EXTENSION_FIXTURES as FIXTURES, extension_fixture,
)
from geometry_fixtures import (
    check_residue_maps,
)
from wd_representations_of_curves import reduction
from wd_representations_of_curves.local_fields import (
    FixedFieldResult, LocalFieldModel,
)
from wd_representations_of_curves.residual_factorization import _generators


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('name', FIXTURES)
def test_arithmetic_components_and_retained_maps(name, examples):
    d, components = examples(name)
    assert isinstance(components, tuple)
    assert sorted((C.valuation_extension().ramification_index(),
                   C.valuation_extension().residue_degree())
                  for C in components) == d['expected']
    for C in components:
        w = C.valuation_extension()
        assert w.restriction(d['F']) is d['vY']
        assert w.restriction(d['M']) is d['vM']
        assert C.constant_base_field_embedding() is C.residue_embedding(d['M'])
        assert (C.constant_base_field()
                is C.constant_base_field_embedding().domain())
        assert C.constant_base_field_embedding().codomain() is C.function_field()
        assert (C.constant_base_field().cardinality()
                == d['vM'].residue_field().cardinality())
        check_residue_maps(d, C)
        certificate = w.restriction_certificate()
        assert certificate['source_fibre'][certificate['index']] == d['vY']
        if name == 'upper_obstruction':
            assert w.residue_field().polynomial().derivative() == 0
            assert C.function_field().is_separable()
            assert C.function_field().constant_base_field().cardinality() == 256
            assert C.constant_base_field().cardinality() == 2


def test_repeated_source_valuations_and_both_source_components():
    d = extension_fixture('split_unramified')
    sources = d['source']
    assert len(sources) == 2
    cs = reduction.base_change_components(sources+sources, d['M'], d['vM'])
    assert len(cs) == 2
    for v in sources:
        fibre = [C for C in cs if C.valuation_extension().restriction(d['F']) == v]
        assert len(fibre) == 1
        assert sum(C.valuation_extension().ramification_index()
                   * C.valuation_extension().residue_degree() for C in fibre) == 2
    # Identical residue-field presentations do not identify the valuations.
    h = d['F'].gen()-d['F'](d['X'].gen())
    extensions = [C.valuation_extension() for C in cs]
    assert len({w(w.embedding(d['F'])(h)) for w in extensions}) == 2


def test_several_lower_valuations_with_a_splitting_key():
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    gauss = GaussValuation(F._ring, QQ.valuation(5))
    sources = [F.valuation(gauss), F.valuation(gauss.augmentation(x*x-2, 1))]
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-2, 'a')
    cs = reduction.base_change_components(sources+sources[:1], M, M.valuation(5))
    assert len(cs) == 3
    for v, size in zip(sources, (1, 2)):
        fibre = [C for C in cs if C.valuation_extension().restriction(F) == v]
        assert len(fibre) == size
        assert sum(C.valuation_extension().ramification_index()
                   * C.valuation_extension().residue_degree() for C in fibre) == 2


def test_extension_objects_and_evidence_are_preserved(monkeypatch):
    original = reduction.extend_component_valuation
    returned = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        returned.extend(result)
        return result

    monkeypatch.setattr(reduction, 'extend_component_valuation', record)
    d = extension_fixture('constants_split')
    cs = reduction.base_change_components([d['vY'], d['vY']], d['M'], d['vM'])
    assert len(cs) == len(returned) == 2
    for C, w in zip(cs, returned):
        assert C.valuation_extension() is w
        assert C.valuation_extension().embedding(d['F']) is w.embedding(d['F'])
        assert (C.valuation_extension().restriction_certificate()['lower']
                is w.restriction_certificate()['lower'])


@pytest.mark.parametrize('certified', [False, True])
def test_fixed_field_provenance(certified):
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    field = FixedFieldResult(model, object(), certified, {'fixture': 'components'})
    F = FunctionField(QQ, 'x')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    C, = reduction.base_change_components([v], field)
    w = C.valuation_extension()
    assert w.field_model() is field
    assert w.field_verification() == ('full' if certified else 'candidate')
    assert w(5) == 1 and w.value_group().gen() == QQ(1)/2
    assert C.constant_base_field().cardinality() == 5


@pytest.mark.parametrize('extra_constants,degree', [(False, 2), (True, 2),
                                                  (True, 3)])
def test_unramified_enlargement_and_composed_residue_maps(extra_constants, degree):
    F, v, M, vM, N, vN = _unramified_fixture(extra_constants, degree)
    C, = reduction.base_change_components([v], M, vM)
    w = C.valuation_extension()
    E = w.domain()
    staged = reduction.base_change_components([w.valuation()], N, vN)
    direct = reduction.base_change_components([v], N, vN)
    expected = 2 if extra_constants and degree == 2 else 1
    assert len(staged) == len(direct) == expected
    assert sum(D.valuation_extension().ramification_index()
               * D.valuation_extension().residue_degree() for D in staged) == degree
    _, from_C = C.isomorphisms()
    for D in staged:
        u = D.valuation_extension()
        assert u.restriction(E) is w.valuation()
        assert u.ramification_index() == 1  # Unramified, without renormalizing.
        assert D.constant_base_field().cardinality() == 5**degree
        matches = [B for B in direct if B.valuation_extension().valuation()
                   == u.valuation()]
        assert len(matches) == 1
        B = matches[0]
        t = B.valuation_extension()
        assert t.domain() is u.domain()
        assert (t.ramification_index()
                == w.ramification_index()*u.ramification_index())
        assert t.residue_degree() == w.residue_degree()*u.residue_degree()
        rho = D.residue_embedding(E)
        to_source, _ = D.isomorphisms(E)
        to_D, _ = D.isomorphisms()
        _, from_B = B.isomorphisms()

        # Use the coordinate maps, even if Sage happens to reuse a parent.
        for z in _generators(C.function_field()):
            image = rho(to_source(from_C(z)))
            h = C.lift(z)
            assert image == D.reduce(u.embedding(E)(h))
            assert image == to_D(from_B(B.reduce(u.embedding(E)(h))))
        for z in _generators(C.constant_base_field()):
            left = rho(to_source(from_C(C.constant_base_field_embedding()(z))))
            _, from_k = C.isomorphisms(M)
            lift = vM.lift(from_k(z))
            to_kN, _ = D.isomorphisms(N)
            assert left == D.constant_base_field_embedding()(
                to_kN(vN.reduce(N(lift))))
        for h in (F.gen(), F.gen()**2+1):
            image = u.embedding(E)(w.embedding(F)(h))
            assert image == t.embedding(F)(h)
            assert D.reduce(image) == to_D(from_B(B.reduce(t.embedding(F)(h))))
        if extra_constants:
            alpha = D.reduce(u.embedding(E)(w.embedding(F)(F.gen())))
            assert alpha*alpha == 2
            assert (alpha**(5**degree) == alpha) == (degree == 2)
    if extra_constants:
        alpha = C.reduce(w.embedding(F)(F.gen()))
        assert alpha**5 != alpha  # The full constants exceed k_M.


def test_invalid_collection_and_wrong_constant_place():
    F = FunctionField(QQ, 'x')
    H = FunctionField(QQ, 't')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    z = H.valuation(GaussValuation(H._ring, QQ.valuation(5)))
    with pytest.raises(ValueError, match='nonempty'):
        reduction.base_change_components([], QQ, QQ.valuation(5))
    with pytest.raises(ValueError, match='identical domain'):
        reduction.base_change_components([v, z], QQ, QQ.valuation(5))
    with pytest.raises(ValueError, match='different restrictions'):
        reduction.base_change_components([v], QQ, QQ.valuation(3))


def test_optional_nonrational_service():
    if not shutil.which('magma'):
        pytest.skip('optional Magma executable unavailable')
    from wd_representations_of_curves.backends.magma import (
        factor_residual_polynomial,
    )

    def fallback(f):
        try:
            return factor_residual_polynomial(f)
        except RuntimeError as error:
            if 'Magma is unavailable' in str(error):
                pytest.skip(str(error))
            raise

    d = extension_fixture('nonrational', fallback)
    cs = reduction.base_change_components([d['vY']], d['M'], d['vM'],
                                         fallback=fallback)
    assert len(cs) == 1
    check_residue_maps(d, cs[0], fallback)


# -----------------------------------------------------------------------------
# Fixtures and helpers
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def examples():
    data = {}

    def get(name):
        if name not in data:
            d = extension_fixture(name)
            cs = reduction.base_change_components([d['vY']], d['M'], d['vM'])
            data[name] = d, cs
        return data[name]
    return get


def _unramified_fixture(extra_constants, degree):
    # M/Q_5 is ramified quadratic. The equations for N/M reduce to
    # irreducible separable polynomials of degrees 2 and 3 over F_5.
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    gv = GaussValuation(F._ring, QQ.valuation(5))
    v = F.valuation(gv.augmentation(x*x-2, 1) if extra_constants else gv)
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-5, 'a')
    vM = M.valuation(5)
    b = PolynomialRing(M, 'b').gen()
    N = M.extension(b*b-2 if degree == 2 else b**3+b+1, 'b')
    vN = vM.extension(N)
    assert vN.value_group() == vM.value_group()
    assert vN.residue_field().cardinality() == 5**degree
    return F, v, M, vM, N, vN
