r"""Exact local splitting fields and tame radical constructions.

These tests check subgroup provenance and relative ramification over an
already ramified field. They do not infer field containment from degrees.

Run from ``code/``::

    sage -python -m pytest -q tests/test_resolving_fields.py
"""

import shutil

import pytest
from sage.all import NumberField, PolynomialRing, QQ, Qp

from wd_representations_of_curves.local_fields import LocalFieldModel
from wd_representations_of_curves.resolving_fields import (
    marking_splitting_field, tame_resolving_extension,
    uniformizer_radical_polynomial,
)

x = PolynomialRing(QQ, 'x').gen()
requires_magma = pytest.mark.skipif(
    not shutil.which('magma'), reason='requires Magma local Galois arithmetic')


def test_radical_over_a_ramified_field_uses_its_uniformizer():
    M = LocalFieldModel(5, x**2-5)
    P, pi = uniformizer_radical_polynomial(M, 3)
    assert M.valuation()(pi) == QQ(1)/2
    assert P == P.parent().gen()**6-5
    # Adjoining a cube root of p instead would only require e divisible
    # by lcm(2, 3). A square root distinguishes the two constructions.
    Q, _ = uniformizer_radical_polynomial(M, 2)
    assert Q == Q.parent().gen()**4-5


def test_uniformizer_need_not_generate_the_unramified_part():
    M = LocalFieldModel(5, x**2-2)
    P, pi = uniformizer_radical_polynomial(M, 3)
    assert M.valuation()(pi) == 1
    assert P.degree() == 3
    assert P == P.parent().gen()**3-5


@pytest.mark.parametrize('m', [0, -1, QQ(1)/2, 3.0, 5, 10])
def test_invalid_radical_exponents(m):
    with pytest.raises((TypeError, ValueError)):
        uniformizer_radical_polynomial(LocalFieldModel(5, x), m)


def test_invalid_marking_coefficients_and_constants():
    v = QQ.valuation(5)
    with pytest.raises(ValueError, match='nonconstant'):
        marking_splitting_field(v, x.parent()(1))
    with pytest.raises(TypeError, match='univariate'):
        marking_splitting_field(v, 5)
    with pytest.raises(TypeError, match='exact rational'):
        marking_splitting_field(v, PolynomialRing(Qp(5), 'x').gen())
    K = NumberField(x**2-5, 'a')
    with pytest.raises(NotImplementedError, match='K = QQ'):
        marking_splitting_field(v.extension(K), x)


@pytest.fixture(scope='module')
def ramified_splitting():
    if not shutil.which('magma'):
        pytest.skip('requires Magma local Galois arithmetic')
    return marking_splitting_field(QQ.valuation(5), (x**2-5)**2)


@requires_magma
def test_marking_field_has_precise_subgroup_provenance(ramified_splitting):
    d = ramified_splitting
    M, H = d['field'], d['subgroup']
    assert M.is_certified()
    assert M.subgroup() is H
    assert H.context() is d['oracle'].galois_context()
    assert H.inertia_subgroup().order() == 1
    assert H.index() == H.context().group().order()
    assert d['marking_polynomial'] == x**2-5
    assert d['uniformizer_value'] == QQ(1)/2


@requires_magma
def test_m_one_reuses_the_certified_field(ramified_splitting):
    d = tame_resolving_extension(ramified_splitting, 1)
    assert d['field'] is ramified_splitting['field']
    assert d['oracle'] is ramified_splitting['oracle']
    assert d['relative_ramification_index'] == 1
    assert d['inclusion']['method'] == 'identity'


@requires_magma
@pytest.mark.parametrize('m', [2, 3])
def test_tame_step_over_ramified_splitting_field(ramified_splitting, m):
    d = tame_resolving_extension(ramified_splitting, m)
    assert d['field'].is_certified()
    assert d['relative_ramification_index'] == m
    assert d['field'].ramification_index() == 2*m
    assert d['tame']
    inclusion = d['inclusion']
    assert inclusion['source_field'] is ramified_splitting['field']
    assert inclusion['target_field'] is d['field']
    assert inclusion['exact_global_embedding'] is None
    assert inclusion['uniformizer_generates_source']
    assert inclusion['source_uniformizer'].minpoly().degree() == (
        ramified_splitting['field'].degree())
    assert d['splitting_polynomial'] == d['radical_polynomial']
    assert not d['splitting_polynomial'] % inclusion['conjugate_radical_polynomial']


@requires_magma
def test_tame_step_keeps_source_when_uniformizer_does_not_generate_it():
    splitting = marking_splitting_field(QQ.valuation(5), x**2-2)
    d = tame_resolving_extension(splitting, 3)
    inclusion = d['inclusion']
    assert not inclusion['uniformizer_generates_source']
    assert inclusion['source_polynomial_divides']
    assert not d['splitting_polynomial'] % inclusion['source_defining_polynomial']
    assert d['field'].is_certified()
    assert d['field'].residue_degree() == 2
    assert d['relative_ramification_index'] == 3


@requires_magma
def test_missing_inertial_part_cannot_masquerade_as_splitting_field(
        ramified_splitting):
    d = dict(ramified_splitting)
    oracle = d['oracle']
    context = oracle.galois_context()
    H = context.inertia_fixed_subgroup(context.inertia_subgroup())
    d.update(subgroup=H, field=oracle.fixed_field(H))
    with pytest.raises(ValueError, match='certified full local splitting field'):
        tame_resolving_extension(d, 1)


@requires_magma
def test_equal_degree_twist_is_not_the_original_splitting_field(
        ramified_splitting):
    d = dict(ramified_splitting)
    oracle = d['oracle']
    context = oracle.galois_context()
    H = context.frobenius_subgroup(1, context.group().gen())
    twisted = oracle.fixed_field(H)
    assert twisted.degree() == d['field'].degree()
    assert twisted.ramification_index() == d['field'].ramification_index()
    assert twisted.residue_degree() == d['field'].residue_degree()
    d.update(subgroup=H, field=twisted)
    with pytest.raises(ValueError, match='certified full local splitting field'):
        tame_resolving_extension(d, 1)
