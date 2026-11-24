r"""Cubic fixed fields under cyclic unramified descent
==================================================

Let K=Q_7 and L=K(ell), ell^6=7. The inertia generator has multiplier
of residue 3. Its restriction to a=ell^2 combines with arithmetic
Frobenius on b^3=2 to give an automorphism of order three. The two
nontrivial restrictions give polynomials T^3-14 and T^3-28.

The exact tower includes zeta_6 globally at the place reducing it to 3.
Synthetic rational centers test restriction, Frobenius, repeated action
and Hensel independently of Magma. Optional live tests use the existing
cyclic-averaging search.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_cubic_hensel.py
"""

import shutil
from copy import deepcopy

import pytest
from sage.all import GF, PolynomialRing, QQ, SymmetricGroup, Zmod, infinity

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_root_of_unity_place_and_degrees():
    E, v, L, vL, zeta, vB = backend.cubic_descent_tower()
    B = zeta.parent()
    assert B.degree() == 2 and len(QQ.valuation(7).extensions(B)) == 2
    assert vB(zeta-3) > 0 and vB(zeta-5) == 0
    other = [w for w in QQ.valuation(7).extensions(B) if w != vB][0]
    assert other(zeta-5) > 0 and other(zeta-3) == 0
    assert v.restriction(B) == vL.restriction(B) == vB
    assert vB(7) == vL(7) == v(7) == 1
    assert vL(L.gen()) == QQ(1)/6 and v(E.gen()) == QQ(1)/3
    assert vL.residue_field().cardinality() == 7
    assert v.residue_field().cardinality() == 7**3
    assert (L.absolute_degree(), E.absolute_degree()) == (12, 18)
    assert (zeta**6, zeta**3, vB.reduce(zeta)) == (1, -1, 3)


@pytest.mark.parametrize('n,twist', [(8, 1), (12, 1), (24, 1), (12, 2)])
def test_exact_centers(n, twist):
    data, E = _data(n, twist)
    d = backend.certify_cubic_representatives(data, twist)
    assert d['hensel_certified'], d.get('remaining')
    assert d['reference_certified']
    assert d['coordinate_bounds'] == (n, n-1, n-1)
    assert d['combined_bound_raw'] == 6*n-4
    assert d['ramified_bound'] == n-QQ(2)/3
    assert d['frobenius_bound'] >= n
    assert d['second_iterate_bound'] == n-QQ(2)/3
    assert d['cyclic_average_bound'] == n-QQ(2)/3
    assert d['derivative_valuation'] == QQ(2)/3
    assert d['hensel_conditions'] == (True, True, True)
    assert d['quantity_error_bounds'][:2] == (infinity, infinity)
    assert d['fixed_field_degree']*d['automorphism_order'] == d['local_degree_E']
    assert d['number_field'].gen()**3 == 7*2**twist
    assert d['valuation'](d['number_field'].gen()) == QQ(1)/3
    a, b = E.gen(), E(E.base_field().gen())
    assert d['invariant'] != a*b**twist
    A, B = d['generator_images']
    assert (A/a)**3 == (B/b)**3 == 1 and A != a and B != b
    assert A*B**twist == a*b**twist


def test_unused_coordinates_and_integer_ceilings():
    data, _ = _data(12)
    data['image'][5] = 7**2
    _, d = backend.certify_cubic_restriction(
        data, 1, backend.cubic_descent_tower())
    assert d['combined_bound_raw'] == 17
    assert d['coordinate_bounds'] == (3, 3, 3)
    assert d['unused_residual_coordinates'][2] == 7**2
    assert all(QQ(b).denominator() == 1 for b in d['coordinate_bounds'])


def test_nontrivial_original_root_embedding_is_retained():
    data, _ = _data(12)
    images = data['root_images']
    data['root_images'] = images[1:]+images[:1]
    unit = data['root_images'][0][1]
    data['basis_rows'][1][2] = unit**2
    data['basis_rows'][2][4] = unit**4
    data['image'][2] = data['q'][1]*unit**2
    d = backend.certify_cubic_representatives(data, 1)
    assert d['hensel_certified'], d.get('remaining')
    L, zeta = d['original_field'], d['root_of_unity']
    assert d['original_root'] == L(zeta)*L.gen()
    assert d['intermediate_generator_in_L'] == (L(zeta)*L.gen())**2
    assert d['intermediate_generator_in_L'] != L.gen()**2


def test_basis_errors_are_accounted_for():
    data, _ = _data(12)
    data['q'][2] = 7**4
    data['basis_rows'][2][0] = 7**2
    data['image'][0] += 7**6
    data['image'][4] += 7**4
    _, d = backend.certify_cubic_restriction(
        data, 1, backend.cubic_descent_tower())
    assert d['restriction_residual_raw'] == infinity
    assert d['basis_bounds_raw'][2] == 12
    assert d['coordinate_bounds'][2] <= 4


def test_repeated_substitution_keeps_the_first_error():
    data, E = _data(12)
    v = backend.cubic_descent_tower()[1]
    a, b = E.gen(), E(E.base_field().gen())
    first = _element(E, data['seed_image'])+7**4
    second = _substitute(first, _element(E, data['transport']),
                          _element(E, data['frobenius_b']))
    data['seed_image'] = _coordinates(first)
    data['seed_image2'] = _coordinates(second)
    d = backend.certify_cubic_representatives(data, 1)
    assert d['hensel_certified'], d.get('remaining')
    assert d['action_conversion_errors']['seed_image2'] == infinity
    assert d['action_bounds']['seed_image'] == 4
    assert d['action_bounds']['seed_image2'] > 4
    assert d['second_iterate_bound'] == d['cyclic_average_bound'] == 4
    assert v(second-a*b) == 4


@pytest.mark.parametrize('twist', [1, 2])
def test_cubic_powers_in_substitution(twist):
    data, E = _data(12, twist)
    v = backend.cubic_descent_tower()[1]
    a, b = E.gen(), E(E.base_field().gen())
    zeta = E(E.base_field().base_field().gen())
    images = [_element(E, data[k]) for k in ('transport', 'frobenius_b')]
    x = 1+7*a+a**2*b**2
    y, bound = backend.substitution_with_error_bound(
        x, *images, QQ(34)/3, QQ(12), v)
    exact = _substitute(x, zeta**(2*twist)*a, zeta**(-2)*b)
    assert bound == QQ(35)/3 and v(y-exact) >= bound
    _, lower = backend.substitution_with_error_bound(
        x/49, *images, QQ(34)/3, QQ(12), v)
    assert lower == bound-2


@pytest.mark.parametrize('fault', ['root_label', 'root_polynomial',
                                    'frobenius', 'b_embedding', 'compositum'])
def test_wrong_field_or_action(fault):
    data, E = _data(12)
    if fault == 'root_label':
        data['root_images'] = [data['root_images'][(-i) % 6] for i in range(6)]
    elif fault == 'root_polynomial':
        data['L_polynomial'][0] = -14
    elif fault == 'frobenius':
        data['frobenius_b'] = deepcopy(data['b'])
    elif fault == 'b_embedding':
        data['b'] = deepcopy(data['frobenius_b'])
    else:
        data['E_polynomial'][0][0] = -14
    d = backend.certify_cubic_representatives(data, 1)
    assert not d['hensel_certified'] and d['remaining']
    assert 'number_field' not in d


@pytest.mark.parametrize('fault', ['polynomial', 'degree', 'derivative',
                                    'strict_invariance', 'precision'])
def test_failed_hensel_hypotheses(fault):
    data, E = _data(12)
    a = E.gen()
    if fault == 'polynomial':
        data['polynomial'][0] += 1
    elif fault == 'degree':
        t = PolynomialRing(QQ, 't').gen()
        P = (t**3-14)*(t-1)
        z = _element(E, data['invariant'])
        data['polynomial'] = P.list()
        data['polynomial_residual'] = _coordinates(P(z))
        data['derivative'] = _coordinates(P.derivative()(z))
    elif fault == 'derivative':
        data['derivative'] = _coordinates(E.zero())
    elif fault == 'strict_invariance':
        z = _element(E, data['invariant'])
        data['invariant_image'] = _coordinates(z+a**2)
        data['invariance'] = _coordinates(a**2)
    else:
        data['image'][2] += 1
    d = backend.certify_cubic_representatives(data, 1)
    assert not d['hensel_certified'] and d['remaining']
    assert 'number_field' not in d
    if fault == 'degree':
        assert d['hensel_conditions'] == (True, True, True)
    elif fault == 'strict_invariance':
        assert d['hensel_lower_bounds'][1] == QQ(2)/3
        assert d['hensel_conditions'] == (True, True, False)


def test_identity_inequalities_do_not_identify_the_subgroup():
    data, E = _data(12)
    z = E.gen()*E(E.base_field().gen())
    data['invariant'] = data['invariant_image'] = _coordinates(z)
    data['polynomial_residual'] = data['invariance'] = _coordinates(E.zero())
    data['derivative'] = _coordinates(3*z**2)
    data['frobenius_b'] = deepcopy(data['b'])
    d = backend.certify_cubic_representatives(data, 1)
    assert not d['frobenius_certified'] and not d['hensel_certified']


@pytest.mark.parametrize('n,twist', [(8, 1), (12, 1), (24, 1), (12, 2)])
def test_numerical_cubic_descent(n, twist):
    d = _experiment(n, twist)
    assert d['hensel_certified'], d.get('remaining')
    assert d['reference_certified']
    assert d['derivative_valuation'] == QQ(2)/3
    assert d['ramified_bound'] >= n-QQ(2)/3
    assert d['frobenius_bound'] >= n-1
    original = d['original_action_data']
    assert original['original_order'] == original['inertia_order'] == 6
    assert original['inertia_intersection_order'] == 2
    assert original['intermediate_degree'] == 3
    assert SymmetricGroup(6)(list(original['generator_permutation'])).order() == 6
    assert d['subgroup'] == dict(J='tau^3', g=f'tau^{twist}', frobenius_degree=1)
    assert d['polynomial'][0] == -7*2**twist


def test_distinct_twists():
    first, second = [_experiment(8, k) for k in (1, 2)]
    assert first['hensel_certified'] and second['hensel_certified']
    assert first['subgroup'] != second['subgroup']
    # By valuation modulo 3, equal Kummer lines would force this unit
    # quotient to be a cube. Cubicity of units is detected in F_7.
    assert GF(7)(second['polynomial'][0]/first['polynomial'][0]) not in {
        x**3 for x in GF(7) if x}


@pytest.mark.parametrize('n', [2, 3, 4])
def test_working_precision_threshold(n):
    if n == 2:
        with pytest.raises((RuntimeError, ArithmeticError)):
            _experiment(n)
        return
    d = _experiment(n)
    assert d['hensel_certified'] == (n == 4)
    if n == 3:
        assert d['restriction_certified'] and d['frobenius_certified']
        assert 'number_field' not in d
        assert 'Hensel inequalities' in d['remaining']


@pytest.mark.parametrize('kwargs', [dict(precision=1), dict(precision=12.0),
                                    dict(twist=0), dict(twist=3)])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        backend.cubic_hensel_experiment(**kwargs)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _data(n, twist=1):
    E = backend.cubic_descent_tower()[0]
    a, b = E.gen(), E(E.base_field().gen())
    Z = Zmod(7**n)
    root = (1+Z(-3).sqrt())/2
    if root % 7 != 3:
        root = 1-root
    assert root**2-root+1 == 0
    images = [[0, int(root**i), 0, 0, 0, 0] for i in range(6)]
    q1 = int(root**(2*twist))+7**(n-1)
    image_a, image_b = q1*a, int(root**(-2))*b
    u = a*b**twist
    u1 = _substitute(u, image_a, image_b)
    u2 = _substitute(u1, image_a, image_b)
    z = (u+u1+u2)/3+7**n*a
    sz = _substitute(z, image_a, image_b)
    data = dict(L_polynomial=[-7, 0, 0, 0, 0, 0, 1],
                U_polynomial=[-2, 0, 0, 1],
                E_polynomial=[[-7, 0, 0], [0]*3, [0]*3, [1, 0, 0]],
                root_images=images,
                basis_rows=[[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
                            [0, 0, 0, 0, 1, 0]],
                image=[0, 0, q1, 0, 0, 0], q=[0, q1, 0],
                polynomial=[-7*2**twist, 0, 0, 1],
                action_data=dict(original_order=6, inertia_order=6,
                    inertia_intersection_order=2, intermediate_degree=3,
                    restricted_label=int(GF(7)(3)**(2*twist)), frobenius_label=4,
                    invariant_exponents=(1, twist),
                    root_labels=(1, 3, 2, 6, 4, 5)))
    for key, value in dict(transport=image_a, b=b, frobenius_b=image_b,
                           seed=u, seed_image=u1, seed_image2=u2, invariant=z,
                           invariant_image=sz, polynomial_residual=z**3-7*2**twist,
                           derivative=3*z**2, invariance=sz-z).items():
        data[key] = _coordinates(value)
    return data, E


def _coordinates(z):
    return [[QQ(q) for q in row] for row in z]


def _element(E, rows):
    return sum(E(QQ(q))*E.gen()**i*E(E.base_field().gen())**j
               for i, row in enumerate(rows) for j, q in enumerate(row))


def _substitute(z, A, B):
    return sum(z.parent()(q)*A**i*B**j for i, row in enumerate(z)
               for j, q in enumerate(row))


def _experiment(n=12, twist=1):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.cubic_hensel_experiment(n, twist=twist)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
