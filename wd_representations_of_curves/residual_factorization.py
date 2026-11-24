r"""Factorization over residue fields
=================================

Let `C` be a finite field or a one-variable function field over a finite
field. A nonzero polynomial `Q` over `C` has a unique factorization into
monic irreducibles, with a unit and positive multiplicities. In the
valuation computations of Section 3 of the manuscript, `C` occurs as a
coefficient field of a residual polynomial. Its presentation may be a
tower of generic polynomial quotients, even when it is a finite field.
Changing that presentation requires an isomorphism, including the chosen
images of all constant and transcendental generators.

``normalize_residue_field`` recursively constructs these maps. Finite
quotients become genuine finite fields; fraction fields become rational
function fields; algebraic extensions remain algebraic. A constant
extension of a rational function field is rewritten over its enlarged
finite constant field. No rationality assertion is made for other curves.
``factor_residual_polynomial`` first tries native Sage, then transports
through these maps. An explicitly supplied exact factorization callable
may handle normalized fields unsupported by Sage. The optional Magma
implementation lives entirely in :mod:`backends.magma
<wd_representations_of_curves.backends.magma>`.
The alternative :mod:`backends.oscar
<wd_representations_of_curves.backends.oscar>` uses exact Hecke arithmetic
in Julia with the same explicitly selected callable interface.

IMPLEMENTATION:

``MacLaneFactorization`` retries an idempotent native valuation operation
after an unsupported residual factorization. The traceback identifies
the actual coefficient parent at ``equivalence_decomposition`` or the
residual irreducibility assertion in ``AugmentedValuation.psi``. Only
that parent's documented ``_factor_univariate_polynomial`` hook is set;
it supplies factors to Sage on the retry. Further parents are treated
in the same way. All instance attributes are restored, including on
failure. No class or source file is patched. This private traceback
adapter is tested with Sage 10.8. Because Sage parents may be shared,
use it serially, without concurrent computations on those same parents.
The callback may run more than once and must have no external side effects.

Product and degree checks verify transport, not irreducibility. The
latter relies on the exact Sage or explicitly selected backend algorithm.
Unsupported presentations raise ``NotImplementedError``; zero is rejected.

EXAMPLES::

    sage: from wd_representations_of_curves.residual_factorization import (
    ....:     normalize_residue_field, factor_residual_polynomial)
    sage: R.<b> = GF(4, 'a')[]
    sage: C = R.quotient(b^2+b+R.base_ring().gen(), 'c')
    sage: N, to_N, from_N = normalize_residue_field(C)
    sage: N.cardinality(), from_N(to_N(C.gen())) == C.gen()
    (16, True)
    sage: S.<z> = C[]
    sage: f = C.gen()*(z-C.gen())^4
    sage: factor_residual_polynomial(f).prod() == f
    True
"""

from time import perf_counter

from sage.all import GF, FunctionField, PolynomialRing, matrix, vector, ZZ
from sage.categories.function_fields import FunctionFields
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.fraction_field import FractionField_generic
from sage.rings.function_field.function_field_rational import RationalFunctionField
from sage.rings.polynomial.polynomial_quotient_ring import PolynomialQuotientRing_generic
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.structure.factorization import Factorization


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def normalize_residue_field(C, *, fallback=None):
    r"""Return an exact native presentation and two inverse coefficient maps.

    INPUT:

    - ``C`` -- exact positive-characteristic field, as a finite field,
      univariate quotient/fraction field, or Sage function-field tower;
    - ``fallback`` -- exact factorization callable (default ``None``), with
      the contract of ``factor_residual_polynomial``.

    OUTPUT: ``(N, forward, inverse)``. The maps are explicit Python
    callables on field elements, retaining the chosen generator images;
    both compositions are checked on every tower generator.

    ASSUMPTIONS:

    Defining quotients are fields. Irreducibility is checked after normalizing
    the coefficient field; product checks alone do not establish it.

    ALGORITHM: normalize the base recursively. For finite extensions choose
    roots of the transported defining polynomials in a native finite field
    and invert the prime-field coordinate matrix. For function fields use
    substitution and retain algebraic equations. Constant extensions of
    rational fields are moved into the finite constant field. This is not
    a genus computation or a general rational parametrization.

    EXAMPLES::

        sage: from wd_representations_of_curves.residual_factorization import (
        ....:     normalize_residue_field)
        sage: C = Frac(GF(3)['t'])
        sage: N, f, g = normalize_residue_field(C)
        sage: g(f((C.gen()+1)/C.gen())) == (C.gen()+1)/C.gen()
        True

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    A root of an irreducible degree-`d` polynomial over a finite field `k`
    generates its degree-`d` extension. With a chosen embedding of `k`,
    the products of its prime-field power basis and the root powers form
    a basis. The inverse coordinate matrix gives the inverse field map.
    Substitution then transports rational functions and algebraic equations.
    The generator checks verify these homomorphisms, not arbitrary callables.
    Irreducibility relies on the exact Sage or selected backend algorithm.
    """
    quotient = isinstance(C, PolynomialQuotientRing_generic)
    if (not C.is_exact() or C.characteristic() <= 0
            or (not quotient and not C.is_field())):
        raise NotImplementedError(f'expected an exact positive-characteristic field: {C}')
    if isinstance(C, FiniteField):
        return C, C, C
    if isinstance(C, RationalFunctionField):
        B = C.constant_base_field()
        N0, to_base, from_base = normalize_residue_field(B, fallback=fallback)
        if not isinstance(N0, FiniteField):
            raise NotImplementedError('rational field needs finite constants')
        if N0 is B:
            return C, C, C
        N = FunctionField(N0, C.variable_name())
        forward = lambda z: _rational_map(C(z), N.gen(), to_base)
        inverse = lambda z: _rational_map(N(z), C.gen(), from_base)
    elif isinstance(C, FractionField_generic):
        ring = C.ring()
        if not isinstance(ring, PolynomialRing_generic):
            raise NotImplementedError('only univariate fraction fields are supported')
        N0, to_base, from_base = normalize_residue_field(
            ring.base_ring(), fallback=fallback)
        if not isinstance(N0, FiniteField):
            raise NotImplementedError('fraction field needs finite constants')
        N = FunctionField(N0, ring.variable_name())
        forward = lambda z: _rational_map(C(z), N.gen(), to_base)
        inverse = lambda z: _rational_map(N(z), C.gen(), from_base)
    elif isinstance(C, PolynomialQuotientRing_generic) or C in FunctionFields():
        B, modulus = _algebraic_data(C)
        N0, to_base, from_base = normalize_residue_field(B, fallback=fallback)
        p = PolynomialRing(N0, 'r')([to_base(c) for c in modulus.list()])
        if quotient:
            factors = factor_residual_polynomial(p, fallback=fallback)
            if len(factors) != 1 or factors[0][1] != 1:
                raise ValueError('residual quotient modulus must be irreducible')
        if isinstance(N0, FiniteField):
            if not p.is_irreducible():
                raise ValueError('residual quotient modulus must be irreducible')
            n, d = N0.degree(), p.degree()
            N = GF(N0.cardinality()**d, 'c')
            if n == 1:
                embedding = N.coerce_map_from(N0)
            else:
                root = N0.modulus().change_ring(N).roots(multiplicities=False)[0]
                embedding = N0.hom([root], N)
            p = p.map_coefficients(embedding)
            root = p.roots(multiplicities=False)[0]
            forward = lambda z: _evaluate(C(z).list(), root,
                                          lambda a: embedding(to_base(a)))
            basis = [C(from_base(N0.gen()**i))*C.gen()**j
                     for j in range(d) for i in range(n)]
            A = matrix(GF(C.characteristic()), [vector(forward(b)) for b in basis])
            inverse_matrix = A.inverse()
            def inverse(z):
                coordinates = vector(N(z))*inverse_matrix
                return sum((C(c)*b for c, b in zip(coordinates, basis)), C.zero())
        elif isinstance(N0, RationalFunctionField) and _constant_polynomial(p):
            k = N0.constant_base_field()
            ring = PolynomialRing(k, 'c')
            D = ring.quotient(ring([k(c) for c in p.list()]), 'c')
            l, to_l, from_l = normalize_residue_field(D, fallback=fallback)
            N = FunctionField(l, N0.variable_name())
            base_to_N = lambda z: _rational_map(N0(z), N.gen(),
                                                lambda a: to_l(D(a)))
            forward = lambda z: _evaluate(C(z).list(), N(to_l(D.gen())),
                                          lambda a: base_to_N(to_base(a)))
            constant_back = lambda a: _evaluate(from_l(a).list(), C.gen(),
                                                lambda b: C(from_base(N0(b))))
            inverse = lambda z: _rational_map(N(z), C(from_base(N0.gen())),
                                               constant_back)
        else:
            if N0 not in FunctionFields():
                raise NotImplementedError(f'missing function-field model for {B}')
            N = N0.extension(p, C.variable_name())
            forward = lambda z: _evaluate(C(z).list(), N.gen(),
                                          lambda a: N(to_base(a)))
            inverse = lambda z: _evaluate(N(z).list(), C.gen(),
                                          lambda a: C(from_base(a)))
    else:
        raise NotImplementedError(
            f'unsupported residue presentation: {type(C).__name__}: {C}')
    _check_maps(C, N, forward, inverse)
    return N, forward, inverse


def factor_residual_polynomial(polynomial, *, fallback=None, statistics=None):
    r"""Factor a residual polynomial exactly in its original coefficient field.

    INPUT:

    - ``polynomial`` -- nonzero univariate polynomial over a supported residue
      field;
    - ``fallback`` -- callable returning an exact irreducible factorization
      over a normalized field (default ``None``);
    - ``statistics`` -- list to which timing records are appended (default
      ``None``).

    OUTPUT: a Sage ``Factorization``, with its unit and all multiplicities.
    The default uses only Sage. To opt into Magma, pass
    :func:`backends.magma.factor_residual_polynomial
    <wd_representations_of_curves.backends.magma.factor_residual_polynomial>`
    explicitly, or select
    :func:`backends.oscar.factor_residual_polynomial
    <wd_representations_of_curves.backends.oscar.factor_residual_polynomial>`
    for the Julia/Hecke alternative. No backend
    is imported here. A supplied callable must have an exact irreducibility
    contract, not merely return factors whose product is correct.

    ALGORITHM: try native factorization, then normalize and retry. Only
    ``NotImplementedError`` permits falling back. Transport the unit and
    factors back and check their product and total degree exactly.

    EXAMPLES::

        sage: from wd_representations_of_curves.residual_factorization import (
        ....:     factor_residual_polynomial)
        sage: R.<z> = GF(3)[]
        sage: factor_residual_polynomial(2*(z+1)^3)
        (2) * (z + 1)^3

    ASSUMPTIONS AND PROOF STATUS:

    The fallback must supply irreducible factors over the exact input field.
    Isomorphisms from :func:`normalize_residue_field` preserve irreducibility,
    units and multiplicities. The product and degree checks verify transport
    only; they do not certify the fallback's irreducibility claim.
    An installed Mac Lane hook is recognized internally to avoid recursive
    native calls; it does not change the mathematical factorization contract.
    """
    native = not getattr(
        getattr(polynomial.base_ring(), '_factor_univariate_polynomial', None),
        '_mac_lane_factorization_hook', False)
    C = polynomial.base_ring()
    if polynomial.is_zero():
        raise ValueError('factorization of zero is undefined')
    if (not C.is_exact() or C.characteristic() <= 0
            or (not isinstance(C, PolynomialQuotientRing_generic)
                and not C.is_field())):
        raise NotImplementedError(
            'residual factorization requires an exact field of positive '
            'characteristic')
    if isinstance(C, PolynomialQuotientRing_generic):
        try:
            if not C.is_field():
                raise ValueError('residual coefficient quotient is not a field')
        except NotImplementedError:
            # Prove irreducibility after recursive normalization instead.
            normalize_residue_field(C, fallback=fallback)
    report = dict(parent=str(C), parent_class=type(C).__name__,
                  polynomial=str(polynomial), degree=polynomial.degree())
    if statistics is not None:
        statistics.append(report)
    start = perf_counter()
    if native:
        try:
            result = _check_factorization(polynomial, polynomial.factor())
            report.update(algorithm='sage-native', native_seconds=perf_counter()-start)
            return result
        except NotImplementedError:
            report['native_seconds'] = perf_counter()-start
    start = perf_counter()
    N, forward, inverse = normalize_residue_field(C, fallback=fallback)
    converted = polynomial.map_coefficients(forward, N)
    report.update(normalized_parent=str(N), conversion_seconds=perf_counter()-start)
    report['generator_images'] = [(str(g), str(forward(g)))
                                  for g in _generators(C)]
    report['inverse_generator_images'] = [(str(g), str(inverse(g)))
                                          for g in _generators(N)]
    start = perf_counter()
    try:
        # If normalization leaves an installed parent unchanged, avoid recursion.
        if N is C and not native:
            raise NotImplementedError(
                'normalization leaves the obstructed parent unchanged')
        factors = converted.factor()
        report['algorithm'] = 'sage-normalized'
    except NotImplementedError as error:
        if fallback is None:
            raise NotImplementedError(
                f'Sage cannot factor over normalized residue field {N}; '
                'select an exact fallback explicitly') from error
        factors = fallback(converted)
        report['algorithm'] = 'explicit-fallback'
    report['factor_seconds'] = perf_counter()-start
    start = perf_counter()
    result = Factorization([(f.map_coefficients(inverse, C), e) for f, e in factors],
                           unit=inverse(factors.unit()), sort=False)
    result = _check_factorization(polynomial, result)
    report['return_seconds'] = perf_counter()-start
    return result


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class MacLaneFactorization:
    r"""Supply exact factors to a native Mac Lane operation, with scoped hooks.

    INPUT:

    - ``fallback`` -- exact factorization callable (default ``None``);
    - ``maximum_parents`` -- positive integer (default 32), bounding the
      number of unsupported coefficient parents treated in one run.

    OUTPUT: ``run(operation)`` returns the native operation's result.
    ``statistics`` records every fallback request and its coefficient field.
    Hooks exist only during ``run`` and are restored in ``finally``.
    ``attempts`` records the wall time of each native attempt, including
    retries. Further residue operations may need another ``run`` call.

    ALGORITHM: retry after a ``NotImplementedError`` at the exact Sage
    ``equivalence_decomposition`` factor call or ``psi`` irreducibility
    check. Set the failing coefficient
    parent's instance hook; further native augmentations may reveal new
    parents. An unrecognized traceback, repeated failure on an installed
    parent, or exhausted bound is an explicit error. No global patch or
    replacement Mac Lane algorithm is used.

    EXAMPLES::

        sage: from wd_representations_of_curves.residual_factorization import (
        ....:     MacLaneFactorization)
        sage: v = QQ.valuation(2)
        sage: R.<t> = QQ[]
        sage: repair = MacLaneFactorization()
        sage: repair
        Mac Lane factorization with native Sage only (parent limit 32)
        sage: len(repair.run(lambda: v.mac_lane_approximants(t^2-2)))
        1
    """

    def __init__(self, *, fallback=None, maximum_parents=32):
        if maximum_parents <= 0 or maximum_parents not in ZZ:
            raise ValueError('maximum_parents must be a positive integer')
        self.fallback = fallback
        self.maximum_parents = maximum_parents
        self.statistics = []
        self.attempts = []

    def run(self, operation):
        r"""Run a native valuation operation with temporary coefficient hooks.

        INPUT: a zero-argument, idempotent ``operation``. It may include
        native extension, refinement, evaluation and residue construction.
        It must not have external side effects, since it can be retried.

        OUTPUT: the unmodified result of ``operation``, or an exception.
        All installed hooks are restored before either is returned.

        ALGORITHM: recognize the two documented Sage 10.8 traceback
        locations, install a checked factorization hook on the failing
        coefficient parent and retry, up to ``maximum_parents`` parents.
        Calls sharing those Sage parents must be serialized.
        """
        installed = []
        try:
            while True:
                start = perf_counter()
                try:
                    return operation()
                except NotImplementedError as error:
                    polynomial = _failed_residual_polynomial(error)
                    if polynomial is None:
                        raise
                    C = polynomial.base_ring()
                    if any(C is entry[0] for entry in installed):
                        raise NotImplementedError(
                            'exact residual factorization remains unsupported '
                            f'over {C}') from error
                    if len(installed) >= self.maximum_parents:
                        raise NotImplementedError(
                            'residual-parent retry limit reached') from error
                    name = '_factor_univariate_polynomial'
                    previous = C.__dict__.get(name, _MISSING)
                    def hook(f, **kwargs):
                        if kwargs and kwargs != {'proof': True}:
                            raise ValueError(
                                'unsupported factorization options in Mac Lane hook')
                        factors = factor_residual_polynomial(
                            f, fallback=self.fallback,
                            statistics=self.statistics)
                        return _check_factorization(f, factors)
                    hook._mac_lane_factorization_hook = True
                    setattr(C, name, hook)
                    installed.append((C, previous))
                finally:
                    self.attempts.append(perf_counter()-start)
        finally:
            for C, previous in reversed(installed):
                if previous is _MISSING:
                    del C._factor_univariate_polynomial
                else:
                    C._factor_univariate_polynomial = previous


    def __repr__(self):
        """Describe the selected factorization support and retry bound."""
        mode = ('native Sage only' if self.fallback is None
                else 'an explicit fallback')
        return (f"Mac Lane factorization with {mode} "
                f"(parent limit {self.maximum_parents})")


# -----------------------------------------------------------------------------
# Helpers: exact coordinate maps and the isolated Sage traceback adapter
# -----------------------------------------------------------------------------


_MISSING = object()


def _evaluate(coefficients, generator, coefficient_map):
    result = generator.parent().zero()
    for c in reversed(coefficients):
        result = result*generator + coefficient_map(c)
    return result


def _rational_map(z, generator, coefficient_map):
    return (_evaluate(z.numerator().list(), generator, coefficient_map) /
            _evaluate(z.denominator().list(), generator, coefficient_map))


def _algebraic_data(C):
    if isinstance(C, PolynomialQuotientRing_generic):
        return C.base_ring(), C.modulus()
    return C.base_field(), C.polynomial()


def _constant_polynomial(p):
    k = p.base_ring().constant_base_field()
    try:
        for c in p.list():
            k(c)
        return True
    except (TypeError, ValueError):
        return False


def _generators(C):
    if isinstance(C, FiniteField):
        return [C.gen()]
    if isinstance(C, RationalFunctionField):
        B = C.constant_base_field()
    elif isinstance(C, FractionField_generic):
        B = C.ring().base_ring()
    else:
        B, _ = _algebraic_data(C)
    return [C.gen()] + [C(g) for g in _generators(B)]


def _check_maps(C, N, forward, inverse):
    if any(inverse(forward(g)) != g for g in _generators(C)) or any(
            forward(inverse(g)) != g for g in _generators(N)):
        raise ArithmeticError('residual coefficient maps are not inverse')


def _check_factorization(polynomial, factors):
    R = polynomial.parent()
    result = Factorization([(R(f), ZZ(e)) for f, e in factors],
                           unit=R.base_ring()(factors.unit()), sort=False)
    if any(f.degree() <= 0 or e <= 0 for f, e in result):
        raise ArithmeticError('invalid factors or multiplicities')
    if sum(f.degree()*e for f, e in result) != polynomial.degree():
        raise ArithmeticError('factor degrees do not sum to the input degree')
    if result.prod() != polynomial:
        raise ArithmeticError('transported factorization has the wrong product')
    return result


def _failed_residual_polynomial(error):
    tb = error.__traceback__
    found = None
    while tb is not None:
        frame = tb.tb_frame
        location = (frame.f_globals.get('__name__'), frame.f_code.co_name)
        if location in (
                ('sage.rings.valuation.inductive_valuation',
                 'equivalence_decomposition'),
                ('sage.rings.valuation.augmented_valuation', 'psi')):
            candidate = frame.f_locals.get('F')
            if hasattr(candidate, 'base_ring') and hasattr(candidate, 'factor'):
                found = candidate
        tb = tb.tb_next
    return found
