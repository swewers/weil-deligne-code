r"""Exact factorizations and temporary Mac Lane hooks
================================================

Coefficient maps must preserve the chosen generators, rather than just
field cardinalities. The finite towers below contain nontrivial constant
embeddings; the function fields include a genus-one curve and a purely
inseparable extension. Known linear factors test unit and multiplicity
transport independently. The genus-one field has no rational model.

Complete native valuation extensions are checked in test_valuation_extensions.
Optional Magma tests skip visibly when its executable or license is
unavailable. No unavailable computation is counted as successful.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_residual_factorization.py
"""

import shutil

import pytest
from sage.all import GF, QQ, ZZ, FunctionField, PolynomialRing, Factorization

from wd_representations_of_curves import residual_factorization as rf
from wd_representations_of_curves.backends import magma as backend
from geometry_fixtures import extension_fixture


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_nested_finite_tower_preserves_all_generators():
    C = _finite_tower()
    N, forward, inverse = rf.normalize_residue_field(C)
    assert N.cardinality() == 256
    for g in rf._generators(C):
        assert inverse(forward(g)) == g
    for g in (N.gen(), 1/(N.gen()+1)):
        assert forward(inverse(g)) == g
    # The finite-field map need not be the implicit coercion chosen by Sage.
    for g in rf._generators(C):
        assert forward(g*g+g+1) == forward(g)**2+forward(g)+1


def test_generic_fraction_field_over_nested_constants():
    C = PolynomialRing(_finite_tower(), 't').fraction_field()
    N, f, g = rf.normalize_residue_field(C)
    z = (C.gen()+C(C.base_ring().base_ring().gen()))/(C.gen()**2+1)
    assert g(f(z)) == z
    assert N.constant_base_field().cardinality() == 256


def test_generic_algebraic_quotient_and_constant_tower():
    K = FunctionField(GF(2), 'x')
    P = PolynomialRing(K, 'b')
    b = P.gen()
    C = P.quotient(b*b+b+1, 'b')
    R = PolynomialRing(C, 'c')
    c = R.gen()
    D = R.quotient(c*c+c+C.gen(), 'c')
    N, f, g = rf.normalize_residue_field(D)
    assert N.constant_base_field().cardinality() == 16
    for z in rf._generators(D):
        assert g(f(z)) == z
    z = PolynomialRing(D, 'z').gen()
    p = D.gen()*(z-D.gen())**4*(z-D(K.gen()))**2
    factors = rf.factor_residual_polynomial(p)
    assert factors.prod() == p
    assert sorted(e for _, e in factors) == [2, 4]


@pytest.mark.parametrize('p', [2, 3])
def test_inseparable_polynomial_with_repeated_factors_and_unit(p):
    K = FunctionField(GF(p), 'x')
    z = PolynomialRing(K, 'z').gen()
    # z^p-x is irreducible over k(x), and has zero derivative.
    f = (K.gen()+1)*(z**p-K.gen())**p*(z+1)**2
    out = rf.factor_residual_polynomial(f)
    assert out.prod() == f
    assert sorted((g.degree(), e) for g, e in out) == [(1, 2), (p, p)]


def test_native_route_does_not_call_optional_backend():
    def forbidden(_):
        raise AssertionError('native Sage factorization must be preferred')
    z = PolynomialRing(GF(3), 'z').gen()
    records = []
    assert rf.factor_residual_polynomial(z*z-1, fallback=forbidden,
                                        statistics=records).prod() == z*z-1
    assert records[0]['algorithm'] == 'sage-native'


def test_nonrational_native_failure_is_explicit():
    L = _elliptic_field(GF(3))
    assert L.genus() == 1
    z = PolynomialRing(L, 'z').gen()
    f = (z-L.gen())**2*(z-L(L.base_field().gen()))
    with pytest.raises(NotImplementedError):
        f.factor()
    with pytest.raises(NotImplementedError, match='select an exact fallback'):
        rf.factor_residual_polynomial(f)


@pytest.mark.parametrize('case', ['elliptic', 'nested', 'inseparable'])
def test_magma_exact_nonrational_and_inseparable_towers(case):
    _require_magma()
    if case == 'inseparable':
        K = FunctionField(GF(4, 'c'), 't')
        b = PolynomialRing(K, 'b').gen()
        L = K.extension(b*b-K.gen(), 'a')
    else:
        L = _elliptic_field(GF(9, 'c'))
        if case == 'nested':
            b = PolynomialRing(L, 'b').gen()
            # A new constant square root: choose a nonsquare in F9.
            c = next(a for a in L.constant_base_field() if not a.is_square())
            L = L.extension(b*b-c, 'd')
    z = PolynomialRing(L, 'z').gen()
    a, t = L.gen(), L(L.rational_function_field().gen())
    f = ((a+t)/(t+1))*(z-a/(t+1))**3*(z-t)**2
    records = []
    result = _magma_factor(f, records)
    assert result.prod() == f
    assert sorted((g.degree(), e) for g, e in result) == [(1, 2), (1, 3)]
    assert records[0]['factor_seconds'] >= 0
    # Exercise the independently replaceable callable interface as well.
    result = rf.factor_residual_polynomial(f, fallback=backend.factor_residual_polynomial)
    assert result.prod() == f


@pytest.mark.parametrize('wrong', ['unit', 'degree', 'multiplicity'])
def test_bad_backend_factorizations_are_rejected(wrong):
    L = _elliptic_field(GF(3))
    z = PolynomialRing(L, 'z').gen()
    f = (z-L.gen())**2
    def bad(Q):
        a = Q.base_ring().gen()
        h = Q.parent().gen()-a
        return Factorization([(h, -1 if wrong == 'multiplicity' else
                               (1 if wrong == 'degree' else 2))],
                             unit=2 if wrong == 'unit' else 1)
    with pytest.raises(ArithmeticError):
        rf.factor_residual_polynomial(f, fallback=bad)


def test_unsupported_input_and_zero_fail_loudly():
    z = PolynomialRing(QQ, 'z').gen()
    with pytest.raises(NotImplementedError, match='positive characteristic'):
        rf.factor_residual_polynomial(z+1)
    with pytest.raises(ValueError, match='zero'):
        rf.factor_residual_polynomial(PolynomialRing(GF(2), 'z').zero())
    C = PolynomialRing(GF(2), ['x', 'y']).fraction_field()
    with pytest.raises(NotImplementedError, match='univariate'):
        rf.normalize_residue_field(C)
    with pytest.raises(NotImplementedError):
        rf.normalize_residue_field(ZZ)


def test_unrelated_errors_and_invalid_limits_are_not_swallowed():
    for limit in (0, -1, QQ(1)/2):
        with pytest.raises(ValueError):
            rf.MacLaneFactorization(maximum_parents=limit)
    def unrelated():
        raise NotImplementedError('unrelated missing operation')
    with pytest.raises(NotImplementedError, match='unrelated missing'):
        rf.MacLaneFactorization().run(unrelated)


@pytest.mark.parametrize('failure', ['bad_product', 'interrupt', 'limit'])
def test_native_hook_restored_on_failure(failure, monkeypatch):
    d = extension_fixture('upper_obstruction')
    E = d['F'].extension_constant_field(d['M']).top()
    lower = d['vX'].extensions(E.base_field())[0]
    # Obtain the actual failed native factorization, without a second
    # diagnostic valuation algorithm or a mock traceback.
    try:
        lower.extensions(E)
    except NotImplementedError as error:
        polynomial = rf._failed_residual_polynomial(error)
    assert polynomial is not None
    C = polynomial.base_ring()
    # An existing instance attribute must be restored exactly as well.
    def old_hook(f, **kwargs):
        raise NotImplementedError('original instance hook')
    monkeypatch.setattr(C, '_factor_univariate_polynomial', old_hook, raising=False)
    if failure == 'bad_product':
        monkeypatch.setattr(rf, 'factor_residual_polynomial', lambda f, *a, **kw:
                            Factorization([(f+1, 1)]))
        expected = ArithmeticError
    elif failure == 'interrupt':
        def interrupted(*a, **kw):
            raise KeyboardInterrupt()
        monkeypatch.setattr(rf, 'factor_residual_polynomial', interrupted)
        expected = KeyboardInterrupt
    else:
        expected = NotImplementedError
    repair = rf.MacLaneFactorization(maximum_parents=1)
    with pytest.raises(expected):
        repair.run(lambda: lower.extensions(E))
    assert C.__dict__['_factor_univariate_polynomial'] is old_hook


def test_reducible_quotient_is_rejected():
    R = PolynomialRing(GF(3), 'b')
    with pytest.raises(ValueError, match='irreducible'):
        rf.normalize_residue_field(R.quotient(R.gen()**2-1, 'b'))


def test_residual_quadratics_are_independently_irreducible():
    # alpha^2+alpha+1=0, b^2+b+alpha=0,
    # c^2+c+alpha*b=0. Absolute traces of the last two constants are 1.
    k = GF(4, 'alpha')
    alpha = k.gen()
    R = PolynomialRing(k, 'b')
    p = R.gen()**2 + R.gen() + alpha
    assert alpha.trace() == 1 and p.is_irreducible()
    l = k.extension(p, 'b')
    b = l.gen()
    a = l(alpha)
    assert a*b + (a*b)**2 + (a*b)**4 + (a*b)**8 == 1
    S = PolynomialRing(l, 'c')
    assert (S.gen()**2 + S.gen() + a*b).is_irreducible()
    assert l.cardinality() == 16


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _finite_tower():
    k = GF(4, 'a')
    R = PolynomialRing(k, 'b')
    b = R.gen()
    l = R.quotient(b*b+b+k.gen(), 'b')
    S = PolynomialRing(l, 'c')
    c = S.gen()
    return S.quotient(c*c+c+l(k.gen())*l.gen(), 'c')


def _elliptic_field(k):
    K = FunctionField(k, 't')
    b = PolynomialRing(K, 'b').gen()
    return K.extension(b*b-(K.gen()**3-K.gen()), 'a')


def _require_magma():
    if not shutil.which('magma'):
        pytest.skip('optional Magma executable unavailable')


def _magma_factor(f, records):
    try:
        return backend.factor_residual_polynomial(f, statistics=records)
    except RuntimeError as error:
        if 'Magma is unavailable' in str(error):
            pytest.skip(str(error))
        raise
