r"""Weight-one characters from arithmetic reductions
================================================

Let the normalization be a disjoint union of smooth projective curves.
Its first cohomology is determined here from constant-field degrees,
genera and rational point counts. Expected Weil characters are computed
independently from specified elliptic Frobenius eigenvalues and finite
group actions; no local Galois realization is asserted.

The tests cover cyclic quotient genera, disconnected reductions, constant
fields, Frobenius orbits and root choices. A small actual elliptic curve
checks the trace convention by finite-field enumeration. Synthetic data
also test inconsistent inputs and shared reductions with weight zero.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_weight_one.py
"""

import pytest
from sage.all import (
    AlternatingGroup, CyclicPermutationGroup, EllipticCurve, GF, QQ, QQbar,
    SymmetricGroup, ZZ, gcd,
)

from wd_representations_of_curves.galois_data import GaloisContext
from wd_representations_of_curves.weil_rep import inertia_types
from wd_representations_of_curves.weight_one import (
    weight_one_frobenius_trace, weight_one_inertia_character,
    weight_one_representation,
)
from wd_representations_of_curves.weight_zero import weight_zero_representation


# -----------------------------------------------------------------------------
# Test functions
# -----------------------------------------------------------------------------


def test_actual_elliptic_point_counts_and_frobenius_convention():
    # Independently enumerate y^2 = x^3 + 3x + 2, including infinity.
    q = 5
    E = EllipticCurve(GF(q), [3, 2])
    counts = {}
    for a in [1, 2]:
        field = GF(q**a, 'z')
        counts[a] = 1 + sum(y*y == x**3 + 3*x + 2
                            for x in field for y in field)
        assert counts[a] == E.change_ring(field).cardinality()
    assert counts == {1: 5, 2: 35}
    context = _trivial_context()
    W = weight_one_representation(context, q, lambda J: [(1, 1)],
                                  lambda r, h: ([(1, 1)], counts[r]))
    alpha = (1 + QQbar(-19).sqrt()) / 10
    _check_character(W, context,
                     lambda r, h: alpha**r + alpha.conjugate()**r)
    assert _trace(W, context, 1, context.group().one()) == QQ(1)/5
    assert _trace(W, context, -1, context.group().one()) == 1


@pytest.mark.parametrize('multiplicity', [1, 2])
def test_disconnected_repeated_eigenvalues(multiplicity):
    context = _trivial_context()
    q = 5
    calls = []
    alpha = (1 + QQbar(-19).sqrt()) / 10

    def data(r, h):
        calls.append((r, h))
        points = multiplicity * (q**r + 1 - _elliptic_power_sum(q, 1, r))
        return [(1, 1)] * multiplicity, points

    W = weight_one_representation(
        context, q, lambda J: [(1, 1)] * multiplicity, data)
    assert W.dimension() == 2 * multiplicity
    assert [r for r, h in calls] == list(range(1, 2 * multiplicity + 1))
    values = [psi.frobenius_value() for rho, psi in W.summands()]
    assert values.count(alpha) == values.count(alpha.conjugate()) == multiplicity
    _check_character(W, context,
                     lambda r, h: multiplicity * (alpha**r
                                                  + alpha.conjugate()**r))


@pytest.mark.parametrize('degree', [2, 3])
def test_constant_field_extension_reconstruction(degree):
    # One elliptic curve over F_(5^degree), viewed over F_5.
    context = _trivial_context()
    q = 5
    Q = q**degree
    alpha = (1 + QQbar(1 - 4*Q).sqrt()) / (2*Q)
    eigenvalues = [root for beta in [alpha, alpha.conjugate()]
                   for root in [beta.nth_root(degree) * QQbar.zeta(degree)**j
                                for j in range(degree)]]

    def data(r, h):
        split = gcd(r, degree)
        components = [(degree // split, 1)] * split
        points = (degree * (q**r + 1
                            - _elliptic_power_sum(Q, 1, r // degree))
                  if r % degree == 0 else 0)
        return components, points

    W = weight_one_representation(context, q, lambda J: [(degree, 1)], data)
    assert W.dimension() == 2 * degree
    _check_character(W, context, lambda r, h: sum(a**r for a in eigenvalues))
    for r in range(1, 7):
        assert weight_one_frobenius_trace(q, [(degree, 1)],
                                          data(r, None)[1], a=r) \
            == _trace(W, context, r, context.group().one())


@pytest.mark.parametrize('a', [1, 2, 3, 4, 6])
def test_disconnected_mixed_constant_degrees(a):
    # P1 over F_5, elliptic curve over F_25, and P1 over F_125.
    q = 5
    c = 1 + (2 if a % 2 == 0 else 0) + (3 if a % 3 == 0 else 0)
    geometric = 2 * _elliptic_power_sum(25, 1, a // 2) if a % 2 == 0 else 0
    points = (q**a + 1) * c - geometric
    assert weight_one_frobenius_trace(q, [(1, 0), (2, 1), (3, 0)],
                                      points, a=a) == QQ(geometric)/q**a


@pytest.mark.parametrize('order', [2, 3, 4, 6])
def test_cyclic_inertia_regular_character_and_generator_reuse(order):
    G = CyclicPermutationGroup(order)
    context = GaloisContext(object(), G, G, G.one())
    calls = []

    def data(J):
        calls.append(frozenset(J))
        return [(1, 1)] * (order // J.order())

    chi = weight_one_inertia_character(context, data)
    assert all(chi(h) == (2*order if h == G.one() else 0) for h in G)
    assert len(calls) == len(set(calls)) == len(ZZ(order).divisors())


def test_inertia_quotient_genus_allows_negative_traces():
    G = CyclicPermutationGroup(2)
    context = GaloisContext(object(), G, G, G.one())
    alpha = (1 + QQbar(-19).sqrt()) / 10

    def data(r, h):
        sign = 1 if h == G.one() else -1
        return [(1, 1)], 5**r + 1 - sign * _elliptic_power_sum(5, 1, r)

    inertia = lambda J: [(1, 1 if J.order() == 1 else 0)]
    chi = weight_one_inertia_character(context, inertia)
    assert [chi(G.one()), chi(G.gen())] == [2, -2]
    W = weight_one_representation(context, 5, inertia, data)
    _check_character(W, context, lambda r, h:
                     (1 if h == G.one() else -1)
                     * (alpha**r + alpha.conjugate()**r))


def test_conjugate_inertia_subgroups_share_genus_request():
    G = SymmetricGroup(3)
    context = GaloisContext(object(), G, G, G.one())
    calls = []

    def data(J):
        calls.append(frozenset(J))
        return [(1, 1)] * len(J.orbits())

    chi = weight_one_inertia_character(context, data)
    assert len(calls) == 3  # trivial, transposition, and C3 subgroups
    assert all(chi(h) == 2 * sum(h(a) == a for a in [1, 2, 3]) for h in G)


def test_s3_orbit_noncanonical_roots_and_pure_eigenvalues():
    G = SymmetricGroup(3)
    I = G.subgroup([G('(1,2,3)')])
    phi = G('(1,2)')
    context = GaloisContext(object(), G, I, phi)
    alpha = QQbar(-QQ(1)/2).sqrt()
    calls = []
    roots = []

    def expected(r, h):
        g = phi**r * G(h)
        return (sum(g(a) == a for a in [1, 2, 3]) - 1) * alpha**r

    def data(r, h):
        calls.append((r, h))
        return [(1, 1)], ZZ(2**r + 1 - 2**r * expected(r, h))

    def choose_root(beta, m):
        roots.append(m)
        return beta.nth_root(m) * QQbar.zeta(m)

    inertia = lambda J: [(1, 1 if J.order() == 1 else 0)]
    for root_choice in [None, choose_root]:
        calls.clear()
        W = weight_one_representation(context, 2, inertia, data,
                                      root_choice=root_choice)
        assert set(calls) == {(2, h) for h in I}
        assert W.dimension() == 2
        _check_character(W, context, expected)
    assert roots == [2]


def test_shared_reductions_and_inertia_catalogue_with_weight_zero():
    data = SharedReductions()
    context = data.context
    chi = weight_one_inertia_character(context, data.inertia_one)
    types = inertia_types(context, chi)
    assert sorted((m, N) for rho, m, N in types) == [(1, 2), (2, 2)]
    data.requests.clear()
    data.reductions.clear()
    W0 = weight_zero_representation(context, data.inertia_zero,
                                    data.frobenius_zero,
                                    invariant_orientation=True)
    catalogue = context.inertia_types()
    first = set(data.reductions)
    W1 = weight_one_representation(context, data.q, data.inertia_one,
                                   data.frobenius_one)
    assert context.inertia_types() is catalogue
    assert {id(rho) for rho, psi in W0.summands()} \
        == {id(rho) for rho, psi in W1.summands()}
    assert len(first) == 7
    assert len(data.reductions) == 10  # only three new reductions for W1
    assert len(data.requests) == 19
    assert len(data.point_requests) == len(set(data.point_requests)) == 9
    _check_character(W0, context, data.graph_trace)
    _check_character(W1, context, data.weight_one_trace)


def test_zero_genus_requires_no_positive_degree_queries():
    context = _trivial_context()

    def forbidden(r, h):
        pytest.fail('no point counts are needed for W1 = 0')

    W = weight_one_representation(context, 5, lambda J: [(2, 0), (1, 0)],
                                  forbidden)
    assert W.dimension() == 0
    assert W.base_field() is context.base_field()


def test_iterators_for_component_data():
    context = _trivial_context()
    W = weight_one_representation(
        context, 5, lambda J: iter([(1, 1)]),
        lambda r, h: (iter([(1, 1)]), {1: 5, 2: 35}[r]))
    assert W.dimension() == 2


@pytest.mark.parametrize('components', [[], [(0, 1)], [(-1, 0)], [(1, -1)],
                                         [(1.0, 1)], [(1, QQ(1)/2)]])
def test_invalid_component_data(components):
    with pytest.raises(ValueError):
        weight_one_inertia_character(_trivial_context(), lambda J: components)


@pytest.mark.parametrize('q', [0, 1, -2, 6, QQ(5)/2, 5.0])
def test_invalid_residue_cardinality(q):
    with pytest.raises(ValueError):
        weight_one_representation(_trivial_context(), q, None, None)


@pytest.mark.parametrize('points', [-1, QQ(1)/2, 5.0, GF(5)(0), 100])
def test_invalid_point_counts(points):
    with pytest.raises(ValueError):
        weight_one_frobenius_trace(5, [(1, 1)], points)


@pytest.mark.parametrize('a', [0, -1, QQ(1)/2, 2.0])
def test_invalid_frobenius_powers(a):
    with pytest.raises(ValueError):
        weight_one_frobenius_trace(5, [(1, 1)], 5, a=a)


def test_no_fixed_components_cannot_have_rational_points():
    with pytest.raises(ValueError, match='Weil trace bound'):
        weight_one_frobenius_trace(5, [(2, 10)], 1)


def test_nonintegral_inertia_character():
    G = CyclicPermutationGroup(5)
    context = GaloisContext(object(), G, G, G.one())
    with pytest.raises(ValueError, match='inertia trace must be an integer'):
        weight_one_inertia_character(
            context, lambda J: [(1, 1 if J.order() == 1 else 0)])


def test_quotient_genus_giving_virtual_character():
    G = CyclicPermutationGroup(2)
    context = GaloisContext(object(), G, G, G.one())
    with pytest.raises(ValueError, match='must be genuine'):
        weight_one_inertia_character(
            context, lambda J: [(1, 1 if J.order() == 1 else 2)])


def test_non_frobenius_invariant_inertia_character():
    G = AlternatingGroup(4)
    I = G.subgroup([G('(1,2)(3,4)'), G('(1,3)(2,4)')])
    context = GaloisContext(object(), G, I, G('(1,2,3)'))
    kernel = I.subgroup([I('(1,2)(3,4)')])
    with pytest.raises(ValueError, match='Frobenius-invariant'):
        weight_one_inertia_character(
            context, lambda J: [(1, 1 if all(h in kernel for h in J) else 0)])


@pytest.mark.parametrize('step', ['inertia', 'frobenius'])
def test_missing_reduction_data(step):
    def missing(*args):
        raise KeyError('missing')
    with pytest.raises(ValueError, match='missing .*reduction data'):
        weight_one_representation(
            _trivial_context(), 5,
            missing if step == 'inertia' else lambda J: [(1, 1)], missing)


@pytest.mark.parametrize('components', [[(1, 0)], [(1, 1), (1, 0)]])
def test_changing_geometric_totals(components):
    with pytest.raises(ValueError, match='geometric totals'):
        weight_one_representation(
            _trivial_context(), 5, lambda J: [(1, 1)],
            lambda r, h: (components, 5))


def test_point_counts_inconsistent_with_inertia_character():
    G = CyclicPermutationGroup(2)
    context = GaloisContext(object(), G, G, G.one())
    # Inertia acts trivially, but data have distinct traces at phi and phi*h.
    def data(r, h):
        return [(1, 1)], 5**r + 1 - (1 if h == G.one() else -1)
    with pytest.raises(ValueError, match='inconsistent trace'):
        weight_one_representation(context, 5, lambda J: [(1, 1)], data)


def test_impure_eigenvalues_even_when_each_trace_satisfies_weil_bound():
    # Constant geometric power sums 2 would give arithmetic eigenvalues 1/5.
    with pytest.raises(ValueError, match='must have weight one'):
        weight_one_representation(
            _trivial_context(), 5, lambda J: [(1, 1)],
            lambda r, h: ([(1, 1)], 5**r - 1))


def test_invalid_root_choice_is_rejected_by_shared_engine():
    with pytest.raises(ValueError, match='chosen root'):
        weight_one_representation(
            _trivial_context(), 5, lambda J: [(1, 1)],
            lambda r, h: ([(1, 1)], {1: 5, 2: 35}[r]),
            root_choice=lambda beta, m: 1)


# -----------------------------------------------------------------------------
# Synthetic arithmetic reductions
# -----------------------------------------------------------------------------


class SharedReductions:
    """Three elliptic components permuted by S3, attached to a rational one.

    Each elliptic vertex has a loop and an edge to the central vertex.
    Thus W0 is the natural permutation character, and W1 is its tensor
    product with elliptic cohomology. The dictionary is supplied test data,
    not a proposed implementation of the arithmetic services.
    """

    def __init__(self):
        self.G = SymmetricGroup(3)
        self.I = self.G.subgroup([self.G('(1,2,3)')])
        self.phi = self.G('(1,2)')
        self.context = GaloisContext(object(), self.G, self.I, self.phi)
        self.q = 5
        self.alpha = (1 + QQbar(-19).sqrt()) / 10
        self.requests = []
        self.point_requests = []
        self.reductions = {}

    def inertia_zero(self, J):
        components, branches = self._inertia(J)
        return [d for d, genus in components], branches

    def inertia_one(self, J):
        return self._inertia(J)[0]

    def frobenius_zero(self, r, h):
        components, branches = self._frobenius(r, h)
        return [d for d, genus in components], branches

    def frobenius_one(self, r, h):
        components, branches = self._frobenius(r, h)
        self.point_requests.append((r, h))
        fixed = sum(d == 1 for d, genus in components) - 1
        points = ((self.q**r + 1) * (fixed + 1)
                  - fixed * _elliptic_power_sum(self.q, 1, r))
        return components, points

    def graph_trace(self, r, h):
        g = self.phi**r * self.G(h)
        return sum(g(a) == a for a in [1, 2, 3])

    def weight_one_trace(self, r, h):
        return self.graph_trace(r, h) * (self.alpha**r
                                         + self.alpha.conjugate()**r)

    def _inertia(self, J):
        if J.order() == 1:
            return self._frobenius(2, self.I.one())  # this fixed field is L
        key = ('inertia', frozenset(J))
        self.requests.append(key)
        if key not in self.reductions:
            self.reductions[key] = ([(1, 0), (1, 1)], [1, 1])
        return self.reductions[key]

    def _frobenius(self, r, h):
        g = self.phi**r * self.G(h)
        key = (r, g)
        self.requests.append(key)
        if key not in self.reductions:
            degrees = [len(c) for c in g.cycle_tuples(singletons=True)]
            self.reductions[key] = ([(1, 0)] + [(d, 1) for d in degrees],
                                    degrees * 2)
        return self.reductions[key]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _trivial_context():
    G = CyclicPermutationGroup(1)
    return GaloisContext(object(), G, G, G.one())


def _elliptic_power_sum(q, t, r):
    # Geometric eigenvalues are the roots of T^2 - t*T + q.
    previous, current = ZZ(2), ZZ(t)
    for a in range(1, r):
        previous, current = current, t*current - q*previous
    return previous if r == 0 else current


def _trace(W, context, r, h):
    g = context.frobenius()**r * context.group()(h)
    return sum(QQbar(rho.character()(g)) * psi.value(r)
               for rho, psi in W.summands())


def _check_character(W, context, expected):
    for r in [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7]:
        for h in context.inertia_subgroup():
            assert _trace(W, context, r, h) == expected(r, h)
    assert all(rho.context() is context for rho, psi in W.summands())
