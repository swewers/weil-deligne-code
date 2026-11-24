r"""Splitting fields and tame resolving extensions
==============================================

Let `K=\mathbb Q_p` and let `S` be a finite marking of the projective
line. Its local splitting field `L_0/K` resolves the potentially
semistable target stabilized by `S`; see [BDWZ2026]_, Section 4,
``prop:marked_projective_line``. For an admissible cover, let `m` be the
least common multiple of the component multiplicities after normalized
constant base change to `L_0`. The geometric preparation computes this
integer; this module constructs the arithmetic extension once it is known.

For `m` prime to `p`, adjoining an `m`-th root of an exact uniformizer
of `L_0` gives a totally tamely ramified extension of degree `m`.
Taking its local Galois closure over the original `K` still gives a tame
extension of `L_0`. The construction below uses one rational polynomial
encoding all conjugate radical equations, and the existing local Galois
oracle. It does not construct a global splitting field.

Exact number-field models represent completions, and the oracle's models
are only identified up to `K`-isomorphism. The returned containment is a
containment of local splitting fields proved by their defining equations;
it is not an embedding between the unrelated exact number-field models.
Constant base changes for geometric checks must therefore be made
independently from `\mathbb Q` to each model.

EXAMPLES::

    sage: from wd_representations_of_curves.resolving_fields import (
    ....:     marking_splitting_field, tame_resolving_extension)
    sage: R.<x> = QQ[]
    sage: d = marking_splitting_field(QQ.valuation(5), x^2-5)  # optional - magma
    sage: d['uniformizer_value']  # optional - magma
    1/2
    sage: e = tame_resolving_extension(d, 3)  # optional - magma
    sage: e['relative_ramification_index']  # optional - magma
    3
    sage: e['field'].is_certified()  # optional - magma
    True
"""

from sage.all import PolynomialRing, QQ, ZZ, gcd
from sage.rings.polynomial.polynomial_element import Polynomial

from .artin_rep import _integer
from .galois_data import LocalGaloisData
from .local_fields import FixedFieldResult, LocalFieldModel


# -----------------------------------------------------------------------------
# Public constructions
# -----------------------------------------------------------------------------


def marking_splitting_field(v_K, marking_polynomial, *, precision=60,
                            maximum_precision=None, search_limit=100):
    r"""Return the certified local splitting field of a finite marking.

    INPUT:

    - ``v_K`` -- the exact normalized `p`-adic valuation on `\mathbb Q`.
    - ``marking_polynomial`` -- nonconstant polynomial over `\mathbb Q`
      or `\mathbb Z`, specifying the finite support of the marking.
    - ``precision`` -- base working precision, default 60.
    - ``maximum_precision`` -- construction retry bound, default ``None``.
    - ``search_limit`` -- positive invariant-search bound, default 100.

    OUTPUT:

    A dictionary containing ``oracle``, certified ``field``, its exact
    ``subgroup`` provenance, ``marking_polynomial`` and
    ``splitting_polynomial``, and an exact ``uniformizer`` with its
    ``uniformizer_value``. The field is the splitting field itself,
    obtained from the inverse image of the trivial inertia subgroup.

    ASSUMPTIONS:

    The valuation and rational coefficient hypotheses are checked.
    This function only splits the finite marking; whether the marking
    contains the branch locus and stabilizes a target model is a separate
    geometric check. An infinity marking needs no extension of constants.

    ALGORITHM:

    Replace the marking polynomial by its monic squarefree part. Construct
    its local Galois oracle and request the precise subgroup with fixed
    field `L_0`, using full verification. Obtain a uniformizer from the
    exact valuation and check its value against the value-group generator.

    MATHEMATICAL JUSTIFICATION:

    The finite support is unchanged by squarefree normalization. The
    inverse image of the trivial subgroup under
    `\operatorname{Gal}(L_0^{\mathrm{nr}}/K)\to\operatorname{Gal}(L_0/K)`
    fixes precisely `L_0`. The oracle certifies that identification; degree
    and residue degree alone are not used to identify this field.

    EXAMPLES::

        sage: from wd_representations_of_curves.resolving_fields import (
        ....:     marking_splitting_field)
        sage: R.<x> = QQ[]
        sage: d = marking_splitting_field(QQ.valuation(5), (x^2-5)^2)  # optional - magma
        sage: d['marking_polynomial']  # optional - magma
        x^2 - 5
        sage: d['field'].subgroup() is d['subgroup']  # optional - magma
        True
    """
    if v_K.domain() is not QQ:
        raise NotImplementedError('the local Galois oracle requires K = QQ')
    p = v_K.residue_field().characteristic()
    if not p.is_prime() or v_K != QQ.valuation(p):
        raise ValueError('v_K must be the normalized p-adic valuation on QQ')
    if not isinstance(marking_polynomial, Polynomial):
        raise TypeError('marking_polynomial must be a univariate polynomial')
    K = marking_polynomial.base_ring()
    if not K.is_exact() or not QQ.has_coerce_map_from(K):
        raise TypeError('marking_polynomial must have exact rational coefficients')
    if marking_polynomial.degree() < 1:
        raise ValueError('marking_polynomial must be nonconstant')
    R = PolynomialRing(QQ, marking_polynomial.parent().variable_name())
    f = R(marking_polynomial).radical().monic()
    oracle = LocalGaloisData(
        p, f, precision=precision, maximum_precision=maximum_precision,
        search_limit=search_limit)
    context = oracle.galois_context()
    J = context.inertia_subgroup().subgroup([])
    H = context.inertia_fixed_subgroup(J)
    M = oracle.fixed_field(H, verification='full')
    pi = M.valuation().uniformizer()
    value = M.valuation()(pi)
    if value != M.valuation().value_group().gen():
        raise AssertionError('bug in marking_splitting_field: wrong uniformizer')
    return dict(
        oracle=oracle, field=M, subgroup=H, marking_polynomial=f,
        splitting_polynomial=f, uniformizer=pi, uniformizer_value=value,
        certification='full',
        field_identification='fixed field of the inverse image of J = 1')


def uniformizer_radical_polynomial(M, m):
    r"""Return the rational equations for all conjugate uniformizer radicals.

    INPUT:

    - ``M`` -- an exact :class:`~.local_fields.LocalFieldModel`.
    - ``m`` -- a positive exact integer prime to its residue characteristic.

    OUTPUT:

    ``(P, pi)`` with ``pi`` an exact uniformizer of `M` and
    `P(T)=\operatorname{minpoly}_{\mathbb Q}(\pi)(T^m)` in `\mathbb Q[T]`.
    All roots of `T^m-\sigma(\pi)` occur among its roots. No assumption
    that the uniformizer generates `M` is made.

    ASSUMPTIONS:

    Exact local-model type, positive integral exponent and tameness are
    checked. The field need not be Galois for this polynomial construction.

    ALGORITHM:

    Compute a uniformizer with Sage's exact valuation, verify its value,
    compute its exact minimal polynomial, and substitute `T^m`.

    MATHEMATICAL JUSTIFICATION:

    The minimal polynomial is the product over the distinct conjugates
    of the uniformizer. Substitution gives the conjugate radical equations.
    Over `M`, `T^m-\pi` is Eisenstein and therefore defines a totally
    ramified extension of degree `m`. Its degree is prime to `p`.

    EXAMPLES::

        sage: from wd_representations_of_curves.local_fields import LocalFieldModel
        sage: from wd_representations_of_curves.resolving_fields import (
        ....:     uniformizer_radical_polynomial)
        sage: R.<x> = QQ[]
        sage: M = LocalFieldModel(5, x^2-5)
        sage: P, pi = uniformizer_radical_polynomial(M, 3)
        sage: P, M.valuation()(pi)
        (T^6 - 5, 1/2)
        sage: uniformizer_radical_polynomial(M, 5)
        Traceback (most recent call last):
        ...
        ValueError: m must be prime to the residue characteristic
    """
    if not isinstance(M, LocalFieldModel):
        raise TypeError('M must be an exact LocalFieldModel')
    m = _integer(m, 'm')
    if m < 1:
        raise ValueError('m must be positive')
    if gcd(m, M.prime()) != 1:
        raise ValueError('m must be prime to the residue characteristic')
    v = M.valuation()
    pi = v.uniformizer()
    if v(pi) != v.value_group().gen():
        raise AssertionError(
            'bug in uniformizer_radical_polynomial: wrong uniformizer value')
    R = PolynomialRing(QQ, 'T')
    P = R(pi.minpoly()) if M.number_field() is not QQ else R.gen()-pi
    return P(R.gen()**m), pi


def tame_resolving_extension(splitting_data, m, *, precision=60,
                             maximum_precision=None, search_limit=100):
    r"""Return a Galois extension with the required tame ramification.

    INPUT:

    - ``splitting_data`` -- dictionary returned by
      :func:`marking_splitting_field`, retaining its certified field `L_0`.
    - ``m`` -- positive exact integer prime to `p`, the required divisibility
      of the relative ramification index over `L_0`.
    - ``precision`` -- base working precision, default 60.
    - ``maximum_precision`` -- construction retry bound, default ``None``.
    - ``search_limit`` -- positive invariant-search bound, default 100.

    OUTPUT:

    A dictionary with final ``oracle``, certified ``field`` and ``subgroup``,
    the original ``splitting_data``, ``m``, ``relative_ramification_index``,
    ``radical_polynomial``, ``splitting_polynomial``, ``uniformizer`` and
    ``inclusion``. The latter records the local containment argument and
    exact polynomial divisibility checks. It supplies no embedding between
    the exact global representatives. For `m=1`, the original field and
    oracle are reused without a further query.

    ASSUMPTIONS:

    The original field must carry full certification for the subgroup
    defining the complete local splitting field. This is checked, along
    with the tame exponent. The caller computes `m` from all components
    after normalized base change to `L_0`; this function does not infer
    multiplicities or claim geometric semistability.

    ALGORITHM:

    Let `Q` define the certified exact model of `L_0` and put
    `P(T)=\operatorname{minpoly}_{\mathbb Q}(\pi)(T^m)`. If the exact
    uniformizer generates that model, use `P`; otherwise use the
    squarefree product `QP`. Request the precise full fixed-field model
    of its local splitting field and check the relative ramification index.

    MATHEMATICAL JUSTIFICATION:

    The exact element `\pi` belongs to the source model. Equality of its
    minimal-polynomial degree with that model's degree therefore proves
    that it generates this same field. In that case the `m`-th powers of
    roots of `P` generate `L_0`, so the factor `Q` is redundant. This uses
    an explicit element of the field, not matching degrees of unrelated
    models. Otherwise, since `L_0/K` is Galois and `Q` defines it locally,
    the local splitting field of `Q` is `L_0`; including `Q` proves
    containment. All conjugates of `\pi` belong to `L_0`
    and remain uniformizers because its unique local valuation is
    Galois-invariant. Over `L_0`, the splitting field of `P` is the
    compositum of radical extensions and the `m`-th roots of unity. Each
    radical extension has degree `m` and is tame; roots of unity of order
    prime to `p` are unramified. Their compositum is tame, and its
    ramification index is divisible by `m`. These conditions are also
    checked on the certified exact final field. The original marking
    splits there by the proved local containment, even when unrelated
    global models do not admit an exact embedding.

    EXAMPLES::

        sage: from wd_representations_of_curves.resolving_fields import (
        ....:     marking_splitting_field, tame_resolving_extension)
        sage: R.<x> = QQ[]
        sage: d = marking_splitting_field(QQ.valuation(5), x^2-5)  # optional - magma
        sage: e = tame_resolving_extension(d, 1)  # optional - magma
        sage: e['field'] is d['field']  # optional - magma
        True
        sage: e['relative_ramification_index']  # optional - magma
        1
    """
    if not isinstance(splitting_data, dict):
        raise TypeError('splitting_data must come from marking_splitting_field')
    M0 = splitting_data['field']
    oracle0 = splitting_data['oracle']
    H0 = splitting_data['subgroup']
    context0 = oracle0.galois_context()
    if (not isinstance(M0, FixedFieldResult) or not M0.is_certified()
            or M0.subgroup() is not H0 or H0.context() is not context0
            or H0.index() != context0.group().order()
            or H0.inertia_subgroup().order() != 1
            or H0.residue_degree() != (context0.group().order()
                                      // context0.inertia_subgroup().order())
            or any(H0.quotient().image(h) != context0.group().one()
                   for h in H0.subgroup().gens())):
        raise ValueError('splitting_data must identify the certified full '
                         'local splitting field')
    m = _integer(m, 'm')
    P, pi = uniformizer_radical_polynomial(M0, m)
    Q = P.parent()(M0.defining_polynomial())
    if m == 1:
        oracle, M, H = oracle0, M0, H0
        splitting_polynomial = splitting_data['splitting_polynomial']
        inclusion = dict(method='identity', exact_global_embedding=None,
                         source_field=M0, target_field=M0)
    else:
        pi_generates = P.degree() == m*M0.degree()
        splitting_polynomial = (P if pi_generates else Q*P).radical().monic()
        if (splitting_polynomial % P != 0
                or (not pi_generates and splitting_polynomial % Q != 0)):
            raise AssertionError('bug in tame_resolving_extension: '
                                 'missing splitting-polynomial factor')
        oracle = LocalGaloisData(
            M0.prime(), splitting_polynomial, precision=precision,
            maximum_precision=maximum_precision, search_limit=search_limit)
        context = oracle.galois_context()
        H = context.inertia_fixed_subgroup(
            context.inertia_subgroup().subgroup([]))
        M = oracle.fixed_field(H, verification='full')
        inclusion = dict(
            method='containment of local splitting fields',
            source_field=M0, target_field=M,
            exact_global_embedding=None,
            source_defining_polynomial=Q,
            source_polynomial_divides=(splitting_polynomial % Q == 0),
            source_uniformizer=pi, uniformizer_generates_source=pi_generates,
            conjugate_radical_polynomial=P, radical_polynomial_divides=True,
            justification=(
                'm-th powers of radical roots contain every conjugate of '
                'the exact uniformizer, which generates the source model'
                if pi_generates else
                'the final splitting polynomial contains both the defining '
                'polynomial of the certified Galois field L0 and every '
                'conjugate radical equation'))
    relative_e = M.ramification_index()/M0.ramification_index()
    if relative_e not in ZZ or relative_e < 1:
        raise AssertionError('bug in tame_resolving_extension: '
                             'nonintegral relative ramification index')
    relative_e = ZZ(relative_e)
    if relative_e % m != 0 or gcd(relative_e, M0.prime()) != 1:
        raise AssertionError('bug in tame_resolving_extension: '
                             'required tame ramification was not obtained')
    return dict(
        oracle=oracle, field=M, subgroup=H, splitting_data=splitting_data,
        m=m, relative_ramification_index=relative_e,
        relative_ramification_verified=True, tame=True,
        radical_polynomial=P, splitting_polynomial=splitting_polynomial,
        uniformizer=pi, uniformizer_value=M0.valuation()(pi),
        inclusion=inclusion, certification='full')
