r"""Admissible reduction of covers of the projective line
=====================================================

Let `K` be an exact number field representing a local field of
characteristic zero, with valuation `v_K`. A geometrically integral
equation in `K(x)[y]` specifies a finite cover of the projective line.
Its discriminant, leading coefficient and coefficient poles give a
finite *superset* of its branch locus, after adjoining infinity. The
model stabilized by this marking is constructed over the original `K`.

The runtime admissibility criterion used here is separation of the branch
locus and separability of every induced inclusion of component residue
fields. In particular, separability of a convenient presentation of the
upper residue field does not suffice. The image of the lower parameter
must have nonzero differential in that field. All coordinate maps and
finite constant embeddings are retained by the existing normalization
operations.

The branch-separating model and its normalization are prepared without an
arithmetic oracle. Normalized constant base changes then expose component
multiplicities relative to the *new* constants. Once both fibres are
reduced, the agreed admissibility criterion supplies the resolution used
by the automatic Weil--Deligne entry points. Reducedness by itself is
not a semistability criterion for arbitrary covers.

The model construction is [BDWZ2026]_, Section 4, Proposition
``prop:marked_projective_line``. The manuscript's admissible-reduction
theorem assumes a prime-to-residue-characteristic geometric Galois group.
The runtime criterion above is the criterion specified for this software;
it does not compute that group or impose that stronger hypothesis.
TODO: Supply the author's precise admissible-reduction justification with
the runtime hypothesis of separable component inclusions, including the
tame multiplicity-killing step and the outgoing-branch interpretation.
The existing model-construction TODOs remain in force as well.

EXAMPLES::

    sage: from wd_representations_of_curves.admissible_reduction import (
    ....:     prepare_admissible_cover, normalized_admissible_fibre,
    ....:     check_admissible_resolution)
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: data = prepare_admissible_cover(QQ.valuation(5), y^2-x)
    sage: data['marking'], data['marking_data']['includes_infinity']
    (x^2 - x, True)
    sage: fibre = normalized_admissible_fibre(data, QQ, QQ.valuation(5))
    sage: check_admissible_resolution(fibre)['resolution_check']['passed']
    True
"""

from sage.all import PolynomialRing, QQ, QQbar, ZZ, lcm
from sage.categories.number_fields import NumberFields
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)
from sage.rings.polynomial.polynomial_element import Polynomial

from .covers import cover_components
from .local_fields import _check_constant_valuation
from .models_of_projective_line import model_from_marking
from .reduction import base_change_components, lift_outgoing_branches
from .residual_factorization import MacLaneFactorization


# -----------------------------------------------------------------------------
# Public constructions
# -----------------------------------------------------------------------------


def prepare_admissible_cover(v_K, equation, *, fallback=None):
    r"""Return the branch-separating model and its admissible normalization.

    INPUT:

    - ``v_K`` -- normalized discrete valuation of an exact number field;
    - ``equation`` -- a polynomial of degree at least two in `K(x)[y]`;
    - ``fallback`` -- residual-factorization callable (default ``None``).

    OUTPUT:

    A dictionary retaining ``base``, ``equation``, ``F_X``, ``F_Y``, the
    cover ``inclusion``, ``marking``, ``marking_data``, the target ``model``
    and ``target_check``, normalized ``components``, outgoing ``branches``
    over the original `K`, and ``residue_checks``. Its ``geometry_status``
    is ``'admissibility_checked'``; no resolving extension has yet been
    constructed. ``integrality_check`` records the exact absolute
    irreducibility test. The marking is a branch-locus superset, not an
    assertion that every marked point is a branch point.

    ASSUMPTIONS:

    Exact coefficient and valuation compatibility, absolute irreducibility,
    generic separability, the target-model checks, and actual residue
    separability are checked. Current valuation operations require a
    number field with a unique place above the residue characteristic.
    Semistability follows under the agreed criterion described in the
    module introduction, with its explicit author TODO; it is not inferred
    from tests or from an arithmetic certificate.

    ALGORITHM:

    Verify the equation, construct its branch superset, and apply
    :func:`~.models_of_projective_line.model_from_marking`. Normalize with
    :func:`~.covers.cover_components`, check each actual residue inclusion,
    and pull back the rooted target's outgoing branches. An inseparable
    component raises ``ValueError``; there is no supplied-geometry fallback.

    MATHEMATICAL JUSTIFICATION:

    The marking construction proves containment of the branch locus.
    Normalization and its residue maps are the valuation constructions
    documented in :func:`~.covers.cover_components`. Admissibility then
    uses the agreed component-separability criterion and the model
    construction, with precisely the author TODOs in the module introduction.

    EXAMPLES::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     prepare_admissible_cover)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: d = prepare_admissible_cover(QQ.valuation(5), y^2-x)
        sage: d['F_Y'].polynomial() == y^2-x
        True
        sage: [r['inseparable_degree'] for r in d['residue_checks']]
        [1]
    """
    if not isinstance(equation, Polynomial):
        raise TypeError('equation must be a univariate polynomial in K(x)[y]')
    X = equation.base_ring()
    if not isinstance(X, RationalFunctionField):
        raise TypeError('equation must have a rational function field K(x) '
                        'as coefficient field')
    K = X.constant_base_field()
    if K not in NumberFields() or not K.is_exact():
        raise TypeError('the constant field K must be an exact number field')
    if v_K.domain() is not K:
        raise ValueError('v_K must have the identical constant field K as domain')
    _check_constant_valuation(v_K)
    if equation.degree() < 2:
        raise ValueError('equation must have degree at least two in y')
    if not equation.is_irreducible():
        raise ValueError('equation must be irreducible over K(x)')
    if equation.gcd(equation.derivative()).degree() != 0:
        raise ValueError('equation must define a generically separable cover')
    integrality = geometric_integrality_check(equation)
    marking, marking_data = branch_locus_marking(equation)
    model = MacLaneFactorization(fallback=fallback).run(
        lambda: model_from_marking(X, v_K, marking))
    target_check = model.check()
    if not target_check['centered']:
        raise AssertionError('bug in prepare_admissible_cover: a marking '
                             'containing infinity did not give a centered model')
    # Division of the entire equation by its leading coefficient preserves
    # its ideal. In particular the constant multiplier of y^n=f(x) remains.
    F = X.extension(equation.monic(), equation.parent().variable_name())
    inclusion = F.coerce_map_from(X)
    components = cover_components(inclusion, model.valuations(),
                                  fallback=fallback)
    checks = tuple(component_residue_degrees(C, X) for C in components)
    if any(r['inseparable_degree'] != 1 for r in checks):
        raise ValueError('automatic admissible reduction does not apply: '
                         'an actual component residue inclusion is inseparable')
    branches = lift_outgoing_branches(model.outgoing_branches(), components)
    return dict(base=(K, v_K), equation=equation, F_X=X, F_Y=F,
                inclusion=inclusion, marking=marking,
                marking_data=marking_data, model=model,
                target_check=target_check, components=components,
                branches=branches, residue_checks=checks,
                integrality_check=integrality,
                separates_branch_locus=True,
                geometry_status='admissibility_checked')


def branch_locus_marking(equation):
    r"""Return a finite branch-locus superset, with infinity understood.

    INPUT: ``equation`` -- a generically separable polynomial in `K(x)[y]`.

    OUTPUT: ``(g, data)``, where the monic squarefree polynomial `g` marks
    at least two finite geometric points. ``data`` retains the discriminant,
    leading coefficient, coefficient denominators, auxiliary rational
    points, and ``includes_infinity=True``. Only this marking is made
    monic and squarefree; the cover equation is preserved.

    ASSUMPTIONS: the coefficient field is rational of characteristic zero,
    and the nonconstant equation is generically separable; these are checked.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Away from coefficient poles and zeros of the leading coefficient, the
    equation is a monic finite algebra after dividing by its leading
    coefficient. Inverting its nonzero discriminant makes this algebra
    etale. Its normalization is therefore unramified there. Take the
    squarefree product of the relevant numerators and denominators, add
    infinity, and add rational points only if its degree is below two.
    Apparent discriminant zeros are retained; no exact branch-locus claim
    is made. Auxiliary points stabilize a marking and are not rigidification.

    EXAMPLES::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     branch_locus_marking)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: g, d = branch_locus_marking(3*y^2-7/(x-2))
        sage: g, d['auxiliary_points']
        (x^2 - 2*x, (0,))
    """
    if (not isinstance(equation, Polynomial)
            or not isinstance(equation.base_ring(), RationalFunctionField)):
        raise TypeError('equation must be a polynomial in K(x)[y]')
    X = equation.base_ring()
    if X.characteristic() != 0 or equation.degree() < 1:
        raise ValueError('equation must be nonconstant in characteristic zero')
    discriminant = equation.discriminant()
    if not discriminant:
        raise ValueError('equation must have nonzero discriminant')
    R = X._ring
    leading = equation.leading_coefficient()
    denominators = tuple(c.denominator() for c in equation.list())
    factors = (discriminant.numerator(), discriminant.denominator(),
               leading.numerator(), leading.denominator(), *denominators)
    g = R.one()
    for a in factors:
        a = R(a)
        if a.degree() > 0:
            radical = a//a.gcd(a.derivative())
            g = g.lcm(radical).monic()
    auxiliary = []
    a = ZZ.zero()
    while g.degree() < 2:
        if g(a):
            g *= R.gen()-a
            auxiliary.append(X.constant_base_field()(a))
        a += 1
    return g, dict(discriminant=discriminant, leading_coefficient=leading,
                   coefficient_denominators=denominators,
                   auxiliary_points=tuple(auxiliary), includes_infinity=True,
                   branch_locus_status='proven_superset')


def geometric_integrality_check(equation):
    r"""Return an exact absolute-irreducibility check for a cover equation.

    INPUT: ``equation`` -- a nonconstant polynomial in `K(x)[y]`, with
    `K` an exact number field.

    OUTPUT: a dictionary with ``passed=True``, ``method``, and the cleared
    primitive ``polynomial``. A geometrically reducible equation raises
    ``ValueError`` rather than being interpreted as one curve.

    ASSUMPTIONS: the displayed equation defines the intended curve; only
    its integral smooth projective function-field model is considered.
    Characteristic zero and the stated exact coefficient presentation
    are required.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Clear denominators and remove content in `K[x]`. Embed `K` in the
    exact algebraic closure of `QQ`, then factor the resulting bivariate
    polynomial. Gauss's lemma identifies its absolute irreducibility with
    geometric integrality of the function field. Any embedding of `K`
    gives the same answer; its choice does not change the original field
    or any cover map. Sage's exact algebraic-number factorization is used.

    EXAMPLES::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     geometric_integrality_check)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: geometric_integrality_check(y^2-x)['passed']
        True
        sage: geometric_integrality_check(y^2-2*x^2)
        Traceback (most recent call last):
        ...
        ValueError: equation is not geometrically integral
    """
    if (not isinstance(equation, Polynomial)
            or not isinstance(equation.base_ring(), RationalFunctionField)):
        raise TypeError('equation must be a polynomial in K(x)[y]')
    X = equation.base_ring()
    K = X.constant_base_field()
    if K not in NumberFields() or equation.degree() < 1:
        raise ValueError('a nonconstant equation over an exact number field '
                         'is required')
    denominator = lcm([c.denominator() for c in equation.list()])
    coefficients = [X(c*denominator).numerator() for c in equation.list()]
    content = X._ring.zero()
    for c in coefficients:
        content = content.gcd(c)
    coefficients = [c//content for c in coefficients]
    B = PolynomialRing(K, names=('x_abs', 'y_abs'))
    x, y = B.gens()
    polynomial = sum(sum(a*x**j for j, a in enumerate(c.list()))*y**i
                     for i, c in enumerate(coefficients))
    embedding = QQbar.coerce_map_from(K)
    if embedding is None:
        embeddings = K.embeddings(QQbar)
        if not embeddings:
            raise NotImplementedError('no exact algebraic-closure embedding '
                                      'is available for K')
        embedding = embeddings[0]
    factors = polynomial.map_coefficients(embedding, QQbar).factor()
    if len(factors) != 1 or factors[0][1] != 1:
        raise ValueError('equation is not geometrically integral')
    return dict(passed=True, method='exact_absolute_factorization',
                polynomial=polynomial)


def residue_inclusion_degrees(inclusion):
    r"""Return separable and inseparable degrees of an actual residue map.

    INPUT: ``inclusion`` -- an exact inclusion `k(t)\to D` of function
    fields over finite fields, with `D` rational or in a simple separable
    presentation.

    OUTPUT: a dictionary retaining ``inclusion``, ``parameter_image``,
    ``degree``, ``separable_degree`` and ``inseparable_degree``. All degrees
    concern this inclusion, not the chosen presentation of `D`.

    ASSUMPTIONS: the supplied morphism is an inclusion respecting its
    specified finite constants. The fields and nonconstant parameter image
    are checked. The normalization operations supply the compatible maps.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    The pole divisor of the parameter image has degree `[D:l(t)]` over
    the declared constant base `l` of `D`; multiplying by `[l:k]` gives
    the total degree. This remains valid if `l` is not the full constant
    field. Over perfect constants, `D/D^p` has degree `p` and the kernel
    of a nonzero derivation is `D^p`. Repeated exact `p`-th roots of the
    parameter image therefore compute its maximal Frobenius factor and
    the inseparable degree. The remaining map is separable because its
    parameter has nonzero differential.

    EXAMPLES:

    Both fields below have separable presentations, but the map does not::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     residue_inclusion_degrees)
        sage: X.<t> = FunctionField(GF(2))
        sage: D.<u> = FunctionField(GF(2))
        sage: r = residue_inclusion_degrees(X.hom([u^4+1]))
        sage: r['separable_degree'], r['inseparable_degree']
        (1, 4)
    """
    C, D = inclusion.domain(), inclusion.codomain()
    if not isinstance(C, RationalFunctionField):
        raise NotImplementedError('the lower residue field must be rational')
    if not (C.constant_base_field().is_finite()
            and D.constant_base_field().is_finite()):
        raise TypeError('residue fields must have finite constant fields')
    if not isinstance(D, RationalFunctionField) and not D.is_separable():
        raise ValueError('the upper residue field needs a separable '
                         'presentation with its retained coordinate map')
    image = inclusion(C.gen())
    if isinstance(D, RationalFunctionField):
        pole_degree = max(image.numerator().degree(),
                          image.denominator().degree())
    else:
        pole_degree = image.divisor_of_poles().degree()
    degree = QQ(pole_degree)*D.constant_base_field().degree()
    degree /= C.constant_base_field().degree()
    if degree not in ZZ or degree <= 0:
        raise ValueError('the residue parameter image must be nonconstant '
                         'with positive integral degree')
    degree = ZZ(degree)
    p, inseparable, parameter = ZZ(D.characteristic()), ZZ.one(), image
    while not parameter.derivative():
        parameter = parameter.nth_root(p)
        inseparable *= p
        if degree % inseparable:
            raise AssertionError('bug in residue_inclusion_degrees: '
                                 'inseparable degree does not divide degree')
    return dict(inclusion=inclusion, parameter_image=image, degree=degree,
                separable_degree=degree//inseparable,
                inseparable_degree=inseparable)


def component_residue_degrees(component, lower=None):
    r"""Return the degrees of a component's actual lower residue inclusion.

    INPUT:

    - ``component`` -- a normalized ``ComponentResidueField``;
    - ``lower`` -- the lower characteristic-zero rational function field
      (default ``None``, using the original source valuation's domain).

    OUTPUT: the dictionary from :func:`residue_inclusion_degrees`, with
    ``component``, ``lower``, ``coordinate_maps`` and ``constant_embedding``
    retained. The latter map is the specified constant-base inclusion,
    which need not be the full constants of the component.

    ASSUMPTIONS: the component was obtained by the existing normalization
    operations, which retain compatible valuation restrictions and field
    embeddings. The lower residue field is rational; this is checked by
    :func:`residue_inclusion_degrees`.

    ALGORITHM: use the stored lift--embed--reduce map, together with its
    inverse coordinate maps, and compute its degrees. For a cover
    normalization, compare the total with its independently computed
    valuation residue degree. No separability is inferred from a choice of
    upper parameter. The mathematical justification is that of
    :func:`residue_inclusion_degrees`.

    EXAMPLES::

        sage: from wd_representations_of_curves.covers import cover_components
        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     component_residue_degrees)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: C, = cover_components(X.coerce_map_from(X), [v])
        sage: component_residue_degrees(C)['degree']
        1
    """
    extension = component.valuation_extension()
    if lower is None:
        lower = extension.source_valuation().domain()
    data = residue_inclusion_degrees(component.residue_embedding(lower))
    if (extension.restriction_certificate().get('kind') == 'cover'
            and lower is extension.source_valuation().domain()
            and data['degree'] != extension.residue_degree()):
        raise AssertionError('bug in component_residue_degrees: residue map '
                             'degree differs from valuation residue degree')
    data.update(component=component, lower=lower,
                coordinate_maps=component.isomorphisms(lower),
                constant_embedding=component.constant_base_field_embedding())
    return data


def component_multiplicity(component):
    r"""Return a normalized component's multiplicity over its new constants.

    INPUT: ``component`` -- a normalized ``ComponentResidueField``.

    OUTPUT: the positive integer `[\Gamma_w:\Gamma_M]`, with `M` the
    component valuation's current constant field. This is not the index
    over its original source valuation or its lower cover valuation.

    ASSUMPTIONS: the component comes from normalization or normalized
    constant base change, with the constant valuation and its compatible
    restriction retained by the extension record.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Divide the least positive value in `\Gamma_M` by that in `\Gamma_w`.
    The divisor of a constant uniformizer has precisely this multiplicity.
    Both valuations retain the same normalization on the original ground
    field, so no renormalization is needed. Integrality is checked.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import (
        ....:     base_change_components)
        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     component_multiplicity)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: C, = base_change_components([v], QQ, QQ.valuation(5))
        sage: component_multiplicity(C)
        1
    """
    w = component.valuation_extension()
    M = w.domain().constant_base_field()
    value = QQ(w.restriction(M).value_group().gen()/w.value_group().gen())
    if value not in ZZ or value <= 0:
        raise AssertionError('bug in component_multiplicity: the constant '
                             'value-group index is not a positive integer')
    return ZZ(value)


def normalized_admissible_fibre(preparation, M, vM=None, *, fallback=None):
    r"""Return normalized target and source fibres after extending constants.

    INPUT:

    - ``preparation`` -- dictionary from :func:`prepare_admissible_cover`;
    - ``M`` -- exact number field or local-field model;
    - ``vM`` -- its valuation (default ``None``, read from a field model);
    - ``fallback`` -- residual-factorization callable (default ``None``).

    OUTPUT:

    A dictionary with ``target_components``, ``source_components``,
    ``branches``, ``target_multiplicities``, ``source_multiplicities``,
    their source least common multiple ``m``, and ``residue_checks``.
    ``field`` and ``preparation`` retain the input objects. The source
    multiplicities are relative to `M`, even when `M/K` is ramified.
    The original valuations and branch input in ``preparation`` are kept.

    ASSUMPTIONS: the exact constant embedding and valuation restrictions
    must satisfy :func:`~.reduction.base_change_components`. Every actual
    residue inclusion after base change is checked again. This function
    neither requires nor asserts that the source fibre is already reduced.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Apply normalized constant base change to both original models, lift
    the original outgoing branches, and compute value-group multiplicities.
    Normalization components are valuation extensions; see [MCLF2026]_,
    Propositions 2.19 and 3.2. Their multiplicities and residue separability
    are computed by the public operations above. No ordinary, unnormalized
    fibre product is substituted for this operation.

    EXAMPLES::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     prepare_admissible_cover, normalized_admissible_fibre)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: d = prepare_admissible_cover(QQ.valuation(5), y^2-5*x)
        sage: f = normalized_admissible_fibre(d, QQ, QQ.valuation(5))
        sage: f['target_multiplicities'], f['source_multiplicities'], f['m']
        ((1,), (2,), 2)
    """
    if preparation.get('geometry_status') != 'admissibility_checked':
        raise ValueError('preparation must come from prepare_admissible_cover')
    targets = base_change_components(preparation['model'].valuations(),
                                     M, vM, fallback=fallback)
    sources = base_change_components(
        [C.valuation_extension().valuation()
         for C in preparation['components']], M, vM, fallback=fallback)
    branches = lift_outgoing_branches(preparation['branches'], sources)
    checks = tuple(component_residue_degrees(
        C, C.valuation_extension().domain().base_field()) for C in sources)
    if any(r['inseparable_degree'] != 1 for r in checks):
        raise ValueError('automatic admissible reduction does not apply: '
                         'a base-changed component residue inclusion '
                         'is inseparable')
    target_multiplicities = tuple(component_multiplicity(C) for C in targets)
    source_multiplicities = tuple(component_multiplicity(C) for C in sources)
    m = ZZ(lcm(source_multiplicities))
    return dict(preparation=preparation, field=M,
                target_components=targets, source_components=sources,
                branches=branches,
                target_multiplicities=target_multiplicities,
                source_multiplicities=source_multiplicities,
                m=m, residue_checks=checks)


def check_admissible_resolution(fibre):
    r"""Return a normalized fibre after checking the resolution criterion.

    INPUT: ``fibre`` -- dictionary from :func:`normalized_admissible_fibre`.

    OUTPUT: the same dictionary, adding ``resolution_check`` with the
    reducedness and residue-separability checks and the named criterion.

    ASSUMPTIONS: the field construction has established splitting of the
    marking and hence resolution of the marked target. This provenance
    is checked separately at the arithmetic construction boundary.

    ALGORITHM:

    Require every target and source multiplicity to be one and every
    actual residue inclusion to be separable. Check rationality of the
    geometric target components. Apply only the agreed admissible-cover
    criterion from this module, with its author TODO, not a claim that all
    reduced normal models are semistable. Failure raises ``ValueError``.

    MATHEMATICAL JUSTIFICATION:

    The constant-uniformizer divisor computes reducedness exactly.
    Applying the agreed admissible-cover criterion additionally uses
    branch separation and the actual residue-map checks, together with
    marking-splitting provenance from the arithmetic construction. Its
    author-proof TODO is stated in the module introduction; the checks
    here do not resolve it.

    EXAMPLES::

        sage: from wd_representations_of_curves.admissible_reduction import (
        ....:     prepare_admissible_cover, normalized_admissible_fibre,
        ....:     check_admissible_resolution)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: d = prepare_admissible_cover(QQ.valuation(5), y^2-x)
        sage: f = normalized_admissible_fibre(d, QQ, QQ.valuation(5))
        sage: check_admissible_resolution(f)['resolution_check']['passed']
        True
    """
    if any(m != 1 for m in fibre['target_multiplicities']):
        raise ValueError('the normalized target fibre is not reduced')
    if any(m != 1 for m in fibre['source_multiplicities']):
        raise ValueError('the normalized source fibre is not reduced')
    if any(r['inseparable_degree'] != 1 for r in fibre['residue_checks']):
        raise ValueError('the normalized residue inclusions are not separable')
    if any(C.genus() != 0 for C in fibre['target_components']):
        raise AssertionError('bug in check_admissible_resolution: a target '
                             'component of the projective line has nonzero genus')
    fibre['resolution_check'] = dict(
        passed=True, target_reduced=True, source_reduced=True,
        residue_inclusions_separable=True,
        criterion='branch_separation_and_separable_component_inclusions',
        justification_status='author_criterion_with_documented_TODO')
    return fibre
