r"""Cyclic descent from embedded intermediate fields
================================================

For L=Q_7(7^(1/6)) or Q_5(5^(1/4)), the order-two inertia subgroup
fixes a proper field F. Arithmetic Frobenius combined with a specified
inertia action descends F K_m to a nontrivial unramified twist of F.
The exact tame Kummer identities distinguish the prescribed subgroups.

Tests check the group identification, exact fields and places, different
cubic twists, and rejection of corrupted invariant/action data or lifts.
Magma tests skip explicitly if the executable or license is unavailable.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_intermediate_descent.py
"""

import shutil

import pytest
from sage.all import GF, PolynomialRing, QQ, SymmetricGroup

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('p,twist', [(7, 1), (7, 2), (5, 1)])
def test_embedded_intermediate_descent(p, twist):
    d = _experiment(p, twist)
    n, m = p-1, (p-1)//2
    context, H = d['context'], d['open_subgroup']
    G = context.group()
    tau = G.gen()
    assert G.order() == n and context.inertia_subgroup() is G
    J, r, g, s = H.descent_parameters()
    assert J == G.subgroup([tau**m])
    assert (r, s, H.index()) == (1, m, m)
    assert g * d['degree_one_image']**-1 in J
    Q = H.quotient()
    assert Q.element(d['degree_one_image'], 1) in H.subgroup()
    assert Q.element(G.one(), 1) not in H.subgroup()
    data = d['action_data']
    assert data['original_order'] == data['inertia_order'] == n
    assert data['inertia_intersection_order'] == 2
    assert data['intermediate_degree'] == m
    permutation = SymmetricGroup(n)(list(data['generator_permutation']))
    assert permutation.order() == n
    c = 3 if p == 7 else 2
    assert data['root_labels'] == tuple(int(GF(p)(c)**i) for i in range(n))
    assert data['restricted_label'] == GF(p)(c)**(2*twist)
    assert data['frobenius_label'] == GF(p)(2)**((p-1)//m)
    assert data['invariant_exponents'] == (1, twist)
    x = d['polynomial'].parent().gen()
    assert d['polynomial'] == x**m-p*2**twist
    assert d['intermediate_polynomial'] == x**m-p
    field, valuation = d['number_field'], d['valuation']
    assert field.defining_polynomial() == d['polynomial']
    assert valuation.restriction(QQ) == QQ.valuation(p)
    assert valuation(field.gen()) == QQ(1)/m
    assert len(QQ.valuation(p).extensions(field)) == 1
    assert d['certified'] and d['precision'] == 60
    assert len(d['attempts']) == 1 and 'error' not in d['attempts'][0]


def test_cubic_subgroups_and_fields_are_distinct():
    first, second = _experiment(7, 1), _experiment(7, 2)
    # Compare the subgroup descriptions using their fixed residue labels.
    signatures = []
    for d in (first, second):
        H = d['open_subgroup']
        Q, tau = H.quotient(), H.context().group().gen()
        signatures.append({(i, r) for i in range(6) for r in range(3)
                           if Q.element(tau**i, r) in H.subgroup()})
    assert signatures[0] != signatures[1]
    # K contains mu_3. Equality of the Kummer lines of 7 and 7*u
    # forces exponent one by valuation modulo 3, hence u must be a cube.
    # A unit is a cube in Q_7 iff its residue is a cube (3 is prime to 7).
    cubes = {a**3 for a in GF(7) if a}
    assert GF(7)(2) not in cubes and GF(7)(4) not in cubes
    # The quotient between the two twists has noncube residue as well.
    assert GF(7)(second['polynomial'][0]/first['polynomial'][0]) not in cubes


def test_quartic_example_agrees_with_quadratic_experiment():
    d = _experiment(5, 1)
    old = backend.quadratic_descent_experiment(5, 5, 2)
    assert d['polynomial'] == old['polynomial']
    assert d['valuation'](d['number_field'].gen()) == QQ(1)/2
    assert not GF(5)(2).is_square()


@pytest.mark.parametrize('args', [(3, 1), (7, 0), (7, 3), (5, 2), (7, 1.0)])
def test_reject_unsupported_examples(args):
    with pytest.raises(ValueError):
        backend.intermediate_descent_experiment(*args)


@pytest.mark.parametrize('kwargs', [dict(initial_precision=1),
                                    dict(initial_precision=20,
                                         maximum_precision=10)])
def test_reject_invalid_precision(kwargs):
    with pytest.raises(ValueError):
        backend.intermediate_descent_experiment(**kwargs)


@pytest.mark.parametrize('key,value', [('invariant_exponents', (1, 2)),
                                      ('restricted_label', 4),
                                      ('frobenius_label', 2)])
def test_uncertified_action_or_invariant_returns_no_field(monkeypatch, key, value):
    actual = backend._intermediate_attempt
    seen = []

    def corrupt(magma, p, twist, c, precision, timings):
        seen.append(precision)
        data = actual(magma, p, twist, c, precision, timings)
        data[key] = value
        return data

    monkeypatch.setattr(backend, '_intermediate_attempt', corrupt)
    with pytest.raises(ArithmeticError, match='certificate failed') as err:
        _experiment(7, 1, initial_precision=30, maximum_precision=60)
    assert seen == [30, 60]
    assert [a['precision'] for a in err.value.attempts] == seen
    assert all('error' in a for a in err.value.attempts)


def test_retry_preserves_exact_action_labels(monkeypatch):
    actual = backend._intermediate_attempt
    labels = []

    def fail_first(magma, p, twist, c, precision, timings):
        data = actual(magma, p, twist, c, precision, timings)
        labels.append(data['root_labels'])
        if len(labels) == 1:
            raise ArithmeticError('injected failed invariant check')
        return data

    monkeypatch.setattr(backend, '_intermediate_attempt', fail_first)
    d = _experiment(7, 2, initial_precision=30, maximum_precision=60)
    assert labels[0] == labels[1]
    assert [a['precision'] for a in d['attempts']] == [30, 60]
    assert 'error' in d['attempts'][0] and 'error' not in d['attempts'][1]


def test_wrong_exact_lift_is_rejected():
    d = _experiment(7, 1)
    x = PolynomialRing(QQ, 'x').gen()
    # Same degree and ramification, but the other subgroup's field.
    with pytest.raises(ArithmeticError, match='certificate failed'):
        backend.certify_intermediate_identity(7, 1, 3, x**3-28,
                                              d['action_data'])


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _experiment(*args, **kwargs):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.intermediate_descent_experiment(*args, **kwargs)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
