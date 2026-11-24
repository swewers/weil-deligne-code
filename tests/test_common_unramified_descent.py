r"""Cyclic descent over a shared unramified subfield
===============================================

For L=Q_5(alpha,b), alpha^4=5 and b^2=2, inertia has order four and
the residue degree is two. Its order-two subgroup fixes F=K(alpha^2,b).
The examples combine the original restricted action with Frobenius on
K_2 or with its square on K_4, with an explicit common K_2 embedding.

Tests check the prescribed subgroup, compatibility, exact field and place,
independent comparisons, and refusal of uncertified data. Magma-dependent
tests skip explicitly when its executable or license is unavailable.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_common_unramified_descent.py
"""

import shutil

import pytest
from sage.all import GF, QQ

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('r', [1, 2])
def test_common_subfield_and_exact_fixed_field(r):
    d = _experiment(r)
    context, H = d['context'], d['open_subgroup']
    G, I, delta = context.group(), context.inertia_subgroup(), context.frobenius()
    assert G.order() == 8 and G.is_abelian() and not G.is_cyclic()
    assert sorted(h.order() for h in G.gens()) == [2, 4]
    assert I.order() == 4 and I.is_cyclic() and delta.order() == 2
    assert delta not in I and G.order()//I.order() == 2
    J, degree, g, s = H.descent_parameters()
    assert (J.order(), degree, s, H.index()) == (2, r, 2, 2*r)
    assert g*d['degree_r_image']**-1 in J
    Q = H.quotient()
    assert Q.element(d['degree_r_image'], r) in H.subgroup()
    data = d['action_data']
    assert (data['original_order'], data['inertia_order'],
            data['residue_degree'], data['intermediate_degree']) == (8, 4, 2, 4)
    assert data['compositum_degree'] == 4*r
    assert data['unramified_degree'] == 2*r
    assert data['restricted_a_label'] == data['unramified_generator_label'] == 4
    assert data['restricted_b_label'] == data['common_label'] == int(GF(5)(-1)**r)
    assert data['original_labels'] == tuple(
        (int(GF(5)(2)**i), int(GF(5)(-1)**j))
        for i in range(4) for j in range(2))
    assert data['invariant_exponents'] == (1, 1)
    assert data['comparison_group_order'] == (8 if r == 1 else 16)
    x = d['polynomial'].parent().gen()
    expected = x**2-10 if r == 1 else x**4-50
    assert d['polynomial'] == expected
    field, v = d['number_field'], d['valuation']
    assert field.degree() == 2*r and field.defining_polynomial() == expected
    assert v.restriction(QQ) == QQ.valuation(5)
    assert v(field.gen()) == QQ(1)/2
    assert v.residue_ring().cardinality() == 5**r
    assert len(QQ.valuation(5).extensions(field)) == 1
    if r == 2:
        b = field.gen()**2/5
        assert b**2 == 2 and b.minpoly().degree() == 2
        # Over the common K_2 the unit b is nonsquare, so this differs
        # from the original F=K_2(sqrt(5)) despite equal e and f.
        assert not v.reduce(b).is_square()
    else:
        assert not GF(5)(2).is_square()
    assert d['certified'] and len(d['attempts']) == 1


@pytest.mark.parametrize('r', [0, 3, 1.0])
def test_unsupported_frobenius_degree(r):
    with pytest.raises(ValueError):
        backend.common_unramified_descent_experiment(r)


@pytest.mark.parametrize('kwargs', [dict(initial_precision=1),
                                    dict(initial_precision=30,
                                         maximum_precision=20)])
def test_invalid_precision(kwargs):
    with pytest.raises(ValueError):
        backend.common_unramified_descent_experiment(**kwargs)


@pytest.mark.parametrize('r', [1, 2])
def test_real_insufficient_precision_is_not_accepted(r):
    with pytest.raises(ArithmeticError, match='exhausted precision 2') as err:
        _experiment(r, initial_precision=2, maximum_precision=2)
    assert [a['precision'] for a in err.value.attempts] == [2]
    assert 'error' in err.value.attempts[0]


def test_rebuild_after_insufficient_precision():
    d = _experiment(2, initial_precision=2, maximum_precision=60)
    assert d['attempts'][0]['precision'] == 2
    assert 'error' in d['attempts'][0]
    assert 'error' not in d['attempts'][-1]
    assert d['precision'] > 2 and d['certified']
    assert d['polynomial'][0] == -50


@pytest.mark.parametrize('key,value', [('restricted_a_label', 1),
                                      ('common_label', 4),
                                      ('unramified_generator_label', 1),
                                      ('invariant_exponents', (0, 2)),
                                      ('lifted_coefficients', (-5, 0, 0, 0, 1))])
def test_bad_action_compatibility_or_certificate_is_rejected(monkeypatch, key, value):
    actual = backend._common_unramified_attempt

    def corrupt(magma, r, precision, timings):
        data = actual(magma, r, precision, timings)
        data[key] = value
        return data

    monkeypatch.setattr(backend, '_common_unramified_attempt', corrupt)
    with pytest.raises(ArithmeticError, match='certificate failed') as err:
        _experiment(2, maximum_precision=60)
    assert len(err.value.attempts) == 1 and 'error' in err.value.attempts[0]


def test_wrong_original_root_labels_are_rejected(monkeypatch):
    actual = backend._common_unramified_attempt

    def corrupt(magma, r, precision, timings):
        data = actual(magma, r, precision, timings)
        data['original_labels'] = tuple(reversed(data['original_labels']))
        return data

    monkeypatch.setattr(backend, '_common_unramified_attempt', corrupt)
    with pytest.raises(ArithmeticError, match='compatible-action certificate'):
        _experiment(1, maximum_precision=60)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _experiment(*args, **kwargs):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.common_unramified_descent_experiment(*args, **kwargs)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
