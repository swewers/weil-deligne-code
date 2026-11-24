r"""Exact residue factorizations with prescribed coefficient embeddings
==================================================================

The Julia backend must preserve factors, nontrivial units and repeated
roots over genus-one fields, hidden constants and inseparable coefficient
presentations. A nonlinear irreducible factor prevents product equality
alone from masquerading as complete factorization. Generic finite towers
exercise the chosen constant embeddings, including their inverses.

These tests do not involve the local Galois oracle or claim geometric
certification. Arithmetic tests skip visibly without the configured Julia
installation; validation and corrupt-transport tests run independently.

EXAMPLES::

    sage -python -m pytest -q tests/test_oscar_factorization.py
"""

from functools import partial
import os
from pathlib import Path
import shutil

import pytest
from sage.all import GF, QQ, ZZ, FunctionField, PolynomialRing, next_prime

from wd_representations_of_curves.backends import oscar
from wd_representations_of_curves import residual_factorization as rf
from wd_representations_of_curves.valuation_extensions import (
    extend_component_valuation,
)
from geometry_fixtures import extension_fixture


requires_oscar = pytest.mark.skipif(
    not (shutil.which(os.environ.get('WD_OSCAR_JULIA', 'julia'))
         and (Path(os.environ.get(
             'WD_OSCAR_PROJECT', '~/.local/share/wd-oscar')).expanduser()
              / 'Project.toml').exists()),
    reason='requires Julia and a configured Hecke/JSON3 project')


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@requires_oscar
@pytest.mark.parametrize('case', ['elliptic', 'nested', 'inseparable'])
def test_function_field_units_multiplicities_and_embeddings(case):
    if case == 'inseparable':
        B = FunctionField(GF(4, 'c'), 't')
        b = PolynomialRing(B, 'b').gen()
        C = B.extension(b*b-B.gen(), 'a')
    else:
        B = FunctionField(GF(9, 'c'), 't')
        b = PolynomialRing(B, 'b').gen()
        C = B.extension(b*b-(B.gen()**3-B.gen()), 'a')
        if case == 'nested':
            c = next(c for c in B.constant_base_field() if not c.is_square())
            b = PolynomialRing(C, 'b').gen()
            C = C.extension(b*b-c, 'd')
    t, a = C(B.gen()), C.gen()
    R = PolynomialRing(C, 'z')
    z = R.gen()
    unit = (a+t)/(t+1)
    f = unit*(z-a/(t+1))**3*(z-t)**2
    records = []
    result = oscar.factor_residual_polynomial(f, statistics=records)
    assert result.prod() == f and result.unit() == unit
    assert dict(result) == {z-a/(t+1): 3, z-t: 2}
    assert records[0]['coefficient_round_trips']
    assert records[0]['product_checked']
    assert records[0]['hecke_version']
    if case == 'nested':
        assert records[0]['constant_field_order'] == 81


@requires_oscar
def test_irreducible_nonlinear_factor_and_fallback_interface():
    oscar_statistics = []
    fallback = partial(oscar.factor_residual_polynomial,
                       statistics=oscar_statistics)
    u = PolynomialRing(GF(3), 'u').gen()
    native = rf.factor_residual_polynomial((u+1)**2, fallback=fallback)
    assert dict(native) == {u+1: 2}
    assert oscar_statistics == []  # Selecting Oscar does not bypass Sage.
    B = FunctionField(GF(3), 't')
    b = PolynomialRing(B, 'b').gen()
    C = B.extension(b*b-(B.gen()**3-B.gen()), 'a')
    R = PolynomialRing(C, 'z')
    z, a = R.gen(), C.gen()
    # This elliptic field has full constants F3, so -1 is not a square.
    f = (a+1)*(z*z+1)*(z-a)**2
    records = []
    result = rf.factor_residual_polynomial(
        f, fallback=fallback, statistics=records)
    assert result.prod() == f
    assert dict(result) == {z*z+1: 1, z-a: 2}
    assert records[0]['algorithm'] == 'explicit-fallback'
    record, = oscar_statistics
    assert all(record[k] for k in (
        'julia_version', 'hecke_version', 'json3_version',
        'coefficient_round_trips', 'product_checked'))
    assert record['julia_seconds'] >= 0
    assert isinstance(record['translation_used'], bool)


@requires_oscar
def test_hidden_constants_are_declared_before_factoring():
    B = FunctionField(GF(3), 't')
    b = PolynomialRing(B, 'b').gen()
    C = B.extension(b*b+1, 'a')
    R = PolynomialRing(C, 'z')
    z, a = R.gen(), C.gen()
    f = (B.gen()+1)*(z*z+1)**3
    records = []
    result = oscar.factor_residual_polynomial(f, statistics=records)
    assert result.prod() == f
    assert dict(result) == {z-a: 3, z+a: 3}
    assert records[0]['constant_field_order'] == 9


@requires_oscar
def test_small_characteristic_shift_exhaustion_is_resolved_exactly():
    B = FunctionField(GF(3), 't')
    b = PolynomialRing(B, 'b').gen()
    C = B.extension(b*b-(B.gen()**3-B.gen()), 'a')
    R = PolynomialRing(C, 'z')
    z, a = R.gen(), C.gen()
    f = z*z-C(B.gen()**3-B.gen())
    records = []
    result = oscar.factor_residual_polynomial(f, statistics=records)
    assert result.prod() == f and dict(result) == {z-a: 1, z+a: 1}
    assert records[0]['translation_used']


@requires_oscar
def test_generic_finite_tower_and_constant_polynomial():
    k = GF(4, 'a')
    R = PolynomialRing(k, 'b')
    b = R.gen()
    C = R.quotient(b*b+b+k.gen(), 'b')
    S = PolynomialRing(C, 'z')
    z, a = S.gen(), C.gen()
    f = (a+C(k.gen()))*(z-a)**4*(z-C(k.gen()))**2
    result = oscar.factor_residual_polynomial(f)
    assert result.prod() == f
    assert dict(result) == {z-a: 4, z-C(k.gen()): 2}
    result = oscar.factor_residual_polynomial(S(a))
    assert len(result) == 0 and result.unit() == a


@requires_oscar
def test_positive_characteristic_irreducible_inseparable_factor():
    B = FunctionField(GF(3), 't')
    R = PolynomialRing(B, 'z')
    z, t = R.gen(), B.gen()
    f = (t+1)*(z**3-t)**3*(z+1)**2
    result = oscar.factor_residual_polynomial(f)
    assert result.prod() == f
    assert dict(result) == {z**3-t: 3, z+1: 2}


@requires_oscar
def test_integer_transport_beyond_machine_precision():
    k = GF(next_prime(ZZ(2)**70))
    R = PolynomialRing(k, 'z')
    z, a = R.gen(), k(ZZ(2)**65+7)
    f = a*(z-a)**2*(z+1)
    result = oscar.factor_residual_polynomial(f)
    assert result.prod() == f and result.unit() == a
    assert dict(result) == {z-a: 2, z+1: 1}


@requires_oscar
def test_native_valuation_extension_uses_exact_julia_fallback():
    records = []
    fallback = partial(oscar.factor_residual_polynomial, statistics=records)
    d = extension_fixture('nonrational', fallback=fallback)
    w, = extend_component_valuation(d['vY'], d['M'], d['vM'],
                                    fallback=fallback)
    assert (w.ramification_index(), w.residue_degree()) == (1, 2)
    assert records and all(r['product_checked'] for r in records)
    for z in rf._generators(w.residue_field()):
        assert w.reduce(w.lift(z)) == z


def test_invalid_input_does_not_start_julia(monkeypatch):
    def forbidden(*args):
        raise AssertionError('invalid input started Julia')
    monkeypatch.setattr(oscar, '_run_julia', forbidden)
    R = PolynomialRing(GF(3), 'z')
    with pytest.raises(ValueError, match='zero'):
        oscar.factor_residual_polynomial(R.zero())
    with pytest.raises(NotImplementedError, match='positive-characteristic'):
        oscar.factor_residual_polynomial(PolynomialRing(QQ, 'z').gen())
    with pytest.raises(NotImplementedError, match='univariate'):
        oscar.factor_residual_polynomial(
            PolynomialRing(GF(3), ['x', 'y']).gen())
    for timeout in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='timeout'):
            oscar.factor_residual_polynomial(R.gen(), timeout=timeout)
    B = PolynomialRing(GF(3), 'b')
    C = B.quotient(B.gen()**2-1, 'b')
    with pytest.raises(ValueError, match='irreducible'):
        oscar.factor_residual_polynomial(PolynomialRing(C, 'z').gen())


@pytest.mark.parametrize('corrupt', ['coefficient', 'unit', 'multiplicity'])
def test_corrupt_external_transport_is_rejected(monkeypatch, corrupt):
    R = PolynomialRing(GF(3), 'z')
    z = R.gen()
    def reply(payload, timeout):
        result = dict(status='ok', samples=payload['samples'], unit='1',
                      factors=[dict(coefficients=['1', '1'], exponent=2)])
        if corrupt == 'coefficient':
            result['samples'] = ['0']*len(payload['samples'])
        elif corrupt == 'unit':
            result['unit'] = '2'
        else:
            result['factors'][0]['exponent'] = 1
        return result
    monkeypatch.setattr(oscar, '_run_julia', reply)
    with pytest.raises(ArithmeticError):
        oscar.factor_residual_polynomial((z+1)**2)


def test_unavailable_julia_is_explicit(monkeypatch):
    monkeypatch.setenv('WD_OSCAR_JULIA', '/no/such/julia')
    with pytest.raises(RuntimeError, match='Julia is unavailable'):
        oscar._run_julia({}, 1)


@requires_oscar
def test_deadline_discards_worker_and_next_requests_succeed():
    oscar._worker.close()
    with pytest.raises(TimeoutError, match='timed out'):
        oscar._run_julia({}, 0.000001)
    assert oscar._worker._process is None
    R = PolynomialRing(GF(3), 'z')
    z = R.gen()
    assert oscar.factor_residual_polynomial(z*z-1).prod() == z*z-1
    process = oscar._worker._process
    assert oscar.factor_residual_polynomial(z*z+1).prod() == z*z+1
    assert oscar._worker._process is process


def test_failed_external_factorization_is_not_returned(monkeypatch):
    monkeypatch.setattr(oscar, '_run_julia', lambda *args:
                        dict(status='error', error='not plausible'))
    R = PolynomialRing(GF(3), 'z')
    with pytest.raises(ArithmeticError, match='not plausible'):
        oscar.factor_residual_polynomial(R.gen()+1)


@requires_oscar
def test_worker_error_contains_versions_instead_of_crashing():
    result = oscar._run_julia(
        dict(field=dict(kind='prime', p='invalid'),
             coefficients=['1'], samples=[]), 60)
    assert result['status'] == 'error' and result['error']
    assert result['versions']['hecke_version']
