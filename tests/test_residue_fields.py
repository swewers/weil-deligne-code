r"""Residue curves, separating coordinates and induced field embeddings
===================================================================

The residue of a type-II valuation is a one-variable function field.
Replacing its presentation must preserve reductions and all specified
constant and component embeddings. These tests check inverse maps and
commuting diagrams for every component fixture, including inseparable
residues and generic finite quotient constants. Independent elliptic
and rational curves supply small genus checks; these are tests only,
not a general genus service. Split components test distinct embeddings
of the same finite constants. The optional Magma example is visibly
skipped when the executable or license is unavailable.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_residue_fields.py
"""

import shutil

import pytest
from sage.all import EllipticCurve, Frac, FunctionField, GaussValuation, GF
from sage.all import NumberField, PolynomialRing, QQ
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)

from geometry_fixtures import (
    SMALL_FIXTURES as SHORT_FIXTURES,
)
from geometry_fixtures import (
    EXTENSION_FIXTURES as FIXTURES, extension_fixture,
)
from geometry_fixtures import (
    check_residue_maps,
)
from wd_representations_of_curves.local_fields import LocalFieldModel, FixedFieldResult
from wd_representations_of_curves.residual_factorization import _generators
from wd_representations_of_curves.residue_fields import (
    ComponentResidueField, residue_function_field,
)
from wd_representations_of_curves.valuation_extensions import (
    extend_component_valuation,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('name', FIXTURES)
def test_complete_fixture_residues_and_commuting_maps(name, residues):
    d, fields = residues(name)
    for C in fields:
        _check_native_model(C.function_field())
        check_residue_maps(d, C)
        assert C.residue_embedding(d['F']) is C.residue_embedding(d['F'])
        w = C.valuation_extension()
        assert C.reduce(w.uniformizer()) == 0
        with pytest.raises(ValueError, match='integral'):
            C.reduce(1/w.uniformizer())


@pytest.mark.parametrize('name', SHORT_FIXTURES)
def test_small_independent_genera(name, residues):
    d, fields = residues(name)
    for C in fields:
        D = C.function_field()
        if name.startswith('good_') or name == 'scaled_disc':
            # z^2=t^3+t+1, including z=5y, t=x/5 for the scaled disc.
            expected = EllipticCurve(D.constant_base_field(), [1, 1]).genus()
        else:
            # The defining residue is rational, possibly over larger constants.
            expected = 0
        assert D.genus() == expected


def test_scaled_generator_and_a_refined_unit(residues):
    d, (C,) = residues('scaled_disc')
    w = C.valuation_extension()
    x = w.embedding(d['X'])(d['X'].gen())
    y = w.embedding(d['F'])(d['F'].gen())
    t, z = C.reduce(x/5), C.reduce(5*y)
    assert z*z == t**3+t+1
    d, (C,) = residues('wild_disc')
    w = C.valuation_extension()
    x = w.embedding(d['X'])(d['X'].gen())
    y = w.embedding(d['F'])(d['F'].gen())
    h = (y-1-x**3/2)/8
    assert w(h) == 0 and C.reduce(h) != 0
    assert C.reduce(1/h) == 1/C.reduce(h)


def test_larger_constants_and_distinct_split_embeddings(residues):
    d, (C,) = residues('constants_trivial')
    w = C.valuation_extension()
    y = C.reduce(w.embedding(d['F'])(d['F'].gen()))
    assert y*y == 2 and y**5 != y
    assert C.residue_embedding(d['M']).domain().cardinality() == 5
    d, fields = residues('constants_split')
    images = []
    for C in fields:
        w = C.valuation_extension()
        # The same source constant has conjugate images on the two components.
        images.append(C.reduce(w.embedding(d['F'])(d['F'].gen())))
        a = C.reduce(w.embedding(d['M'])(d['M'].gen()))
        kmap = C.residue_embedding(d['M'])
        to_k, _ = C.isomorphisms(d['M'])
        assert kmap(to_k(d['vM'].reduce(d['M'].gen()))) == a
        assert a*a == 2
    assert images[0] == -images[1] and images[0] != images[1]


def test_long_inseparable_residue_over_generic_constants(residues):
    d, (C,) = residues('upper_obstruction')
    w = C.valuation_extension()
    raw, D = w.residue_field(), C.function_field()
    assert raw.polynomial().derivative() == 0
    assert D.is_separable() and D.degree() == 1
    assert isinstance(D.constant_base_field(), FiniteField)
    assert D.constant_base_field().cardinality() == 256
    y = w.embedding(d['F'])(d['F'].gen())
    x = w.embedding(d['X'])(d['X'].gen())
    a = w.embedding(d['M'])(d['M'].gen())
    q = y*y+y+1
    r = q*q+2*q+4*y
    s = r*r+8*r+32*y*q
    assert w(s/a**17) == 0
    assert C.reduce(s/a**17)**2 == C.reduce(x)
    # u^2=x gives the independent rational parametrization x=u^2.
    assert D.genus() == 0
    assert C.residue_embedding(d['M']).domain().cardinality() == 2


@pytest.mark.parametrize('kind', ['rational', 'separable', 'char_two'])
def test_suitable_native_fields_are_retained(kind):
    k = GF(2) if kind == 'char_two' else GF(5)
    B = FunctionField(k, 't')
    t = B.gen()
    y = PolynomialRing(B, 'y').gen()
    if kind == 'rational':
        C = B
    elif kind == 'char_two':
        C = B.extension(y*y+y-(t**3+t), 'y')
    else:
        C = B.extension(y*y-(t**3+t+1), 'y')
    D, f, g = residue_function_field(C)
    assert D is C
    _check_isomorphism(C, D, f, g)
    if kind == 'char_two':
        assert D.genus() == EllipticCurve(k, [0, 0, 1, 1, 0]).genus() == 1


@pytest.mark.parametrize('kind', ['fraction', 'quotient', 'native_inseparable'])
def test_generic_constants_and_iterated_presentations(kind):
    k = GF(4, 'a')
    R = PolynomialRing(k, 'b')
    b = R.gen()
    l = R.quotient(b*b+b+k.gen(), 'b')
    B = Frac(PolynomialRing(l, 't')) if kind == 'fraction' else FunctionField(l, 't')
    if kind == 'fraction':
        C = B
    else:
        S = PolynomialRing(B, 'z')
        z = S.gen()
        if kind == 'quotient':
            C = S.quotient(z*z+z+B.gen()**3+B.gen(), 'z')
        else:
            C = B.extension(z*z-B.gen(), 'z')
    D, f, g = residue_function_field(C)
    _check_native_model(D)
    _check_isomorphism(C, D, f, g)
    assert D.constant_base_field().cardinality() == 16
    assert D.genus() == (1 if kind == 'quotient' else 0)


def test_nonconstant_function_field_tower():
    B = FunctionField(GF(5), 't')
    y = PolynomialRing(B, 'y').gen()
    L = B.extension(y*y-(B.gen()**3+B.gen()+1), 'y')
    z = PolynomialRing(L, 'z').gen()
    C = L.extension(z*z-L.gen(), 'z')
    D, f, g = residue_function_field(C)
    _check_native_model(D)
    _check_isomorphism(C, D, f, g)


def test_fractional_lower_residue_map():
    X = FunctionField(QQ, 'x')
    x = X._ring.gen()
    vK = QQ.valuation(5)
    v = X.valuation(GaussValuation(X._ring, vK).augmentation(x, QQ(1)/2))
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-5, 'a')
    w, = extend_component_valuation(v, M, vK.extension(M))
    C = ComponentResidueField(w)
    t = C.reduce(w.embedding(X)(X.gen()**2/5))
    s = C.reduce(w.embedding(X)(X.gen())/w.embedding(M)(M.gen()))
    assert t == s*s
    to_source, _ = C.isomorphisms(X)
    assert C.residue_embedding(X)(to_source(v.reduce(X.gen()**2/5))) == t


def test_relative_constants_embedding():
    a = PolynomialRing(QQ, 'a').gen()
    K = NumberField(a*a-2, 'a')
    b = PolynomialRing(K, 'b').gen()
    M = K.extension(b*b-5, 'b')
    vK = K.valuation(5)
    X = FunctionField(K, 'x')
    v = X.valuation(GaussValuation(X._ring, vK))
    w, = extend_component_valuation(v, M, vK.extension(M))
    C = ComponentResidueField(w)
    kmap = C.residue_embedding(M)
    to_k, _ = C.isomorphisms(M)
    assert kmap.domain().cardinality() == 25
    alpha = w.restriction(M).reduce(M(K.gen()))
    assert kmap(to_k(alpha)) == C.reduce(w.embedding(X)(X(K.gen())))


def test_candidate_status_and_invalid_queries():
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    result = FixedFieldResult(model, object(), False, {'input': 'test'})
    X = FunctionField(QQ, 'x')
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    w, = extend_component_valuation(v, result)
    C = ComponentResidueField(w)
    assert C.valuation_extension() is w
    assert C.valuation_extension().field_model() is result
    assert C.valuation_extension().field_verification() == 'candidate'
    with pytest.raises(ValueError, match='no restriction'):
        C.residue_embedding(NumberField(a*a+1, 'i'))
    with pytest.raises(TypeError, match='ComponentValuationExtension'):
        ComponentResidueField(v)


@pytest.mark.parametrize('C', [QQ, GF(7), FunctionField(QQ, 't'),
                             Frac(PolynomialRing(GF(3), 'x,y'))])
def test_unsupported_or_wrong_dimension(C):
    with pytest.raises(NotImplementedError):
        residue_function_field(C)


def test_reducible_generic_quotient_rejected():
    B = FunctionField(GF(5), 't')
    R = PolynomialRing(B, 'z')
    z = R.gen()
    with pytest.raises(ValueError, match='irreducible'):
        residue_function_field(R.quotient(z*z-1, 'z'))


def test_optional_nonrational_residue():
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

    d = extension_fixture('nonrational', fallback)
    ws = extend_component_valuation(d['vY'], d['M'], d['vM'], fallback=fallback)
    for w in ws:
        C = ComponentResidueField(w, fallback=fallback)
        _check_native_model(C.function_field())
        check_residue_maps(d, C, fallback)


# -----------------------------------------------------------------------------
# Fixtures and helpers
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def residues():
    examples = {}

    def get(name):
        if name not in examples:
            d = extension_fixture(name)
            ws = extend_component_valuation(d['vY'], d['M'], d['vM'])
            examples[name] = d, [ComponentResidueField(w) for w in ws]
        return examples[name]
    return get


def _check_native_model(D):
    assert isinstance(D.constant_base_field(), FiniteField)
    if not isinstance(D, RationalFunctionField):
        assert isinstance(D.base_field(), RationalFunctionField)
        assert D.is_separable()


def _check_isomorphism(C, D, f, g):
    for A, forward, inverse in ((C, f, g), (D, g, f)):
        gens = _generators(A)
        for z in gens + [sum(gens)]:
            assert inverse(forward(z)) == z
            if z != -1:
                h = (z*z+z+1)/(z+1)
                assert inverse(forward(h)) == h
