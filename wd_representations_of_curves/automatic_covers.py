r"""Weil--Deligne representations from admissible equations
========================================================

Let `Y/K` be the smooth projective curve defined by an absolutely
irreducible equation over `K(x)`. A branch-separating rooted model of
`\mathbb P^1_K` and its normalization give the geometric input for
`\mathrm{WD}(H^1(Y))`. The automatic route applies the author's
admissibility criterion: branch separation and separability of every
actual component residue inclusion. It constructs a resolving field by
splitting a finite marking and then killing the remaining multiplicities
by a tame extension, followed by local Galois closure over the original
ground field.

The geometric functions in :mod:`~.admissible_reduction` are usable
without Magma or representation reconstruction. The arithmetic preparation
and the two entry functions here currently require `K=\mathbb Q`, with
its normalized `p`-adic valuation. All fields and equations are exact;
finite-precision coefficient fields are not supported. The original
component valuations and outgoing branches remain over `K` throughout
the final computation.

``precision`` is a computational option for the retained local Galois
context. If its exact polynomial-lifting checks reject an auxiliary
fixed field, rerun the entry function with a larger value (for example
240); this rebuilds the context and keeps full certification. There is
no automatic retry with weaker arithmetic verification.

The runtime checks and their mathematical justification are recorded
separately from fixed-field certification and the final dimension check.
The admissibility criterion and the marking-model construction retain
the author TODOs documented in :mod:`~.admissible_reduction`; a successful
computation does not remove those proof obligations.

EXAMPLES::

    sage: from wd_representations_of_curves.automatic_covers import (
    ....:     superelliptic_equation, weil_deligne_from_superelliptic)
    sage: R.<x> = QQ[]
    sage: superelliptic_equation(QQ.valuation(5), 2*x*(x-1)^2, 3)
    y^3 - 2*x^3 + 4*x^2 - 2*x
    sage: WD, data = weil_deligne_from_superelliptic(  # optional - magma, long time
    ....:     QQ.valuation(5), x*(x-1), 2)
    sage: WD.dimension(), data['verification']  # optional - magma, long time
    (0, 'full')
"""

from sage.all import FunctionField, PolynomialRing, QQ, ZZ, gcd
from sage.rings.integer import Integer
from sage.rings.polynomial.polynomial_element import Polynomial

from .admissible_reduction import (
    prepare_admissible_cover, normalized_admissible_fibre,
    check_admissible_resolution,
)
from .compute import weil_deligne_representation
from .local_fields import _check_constant_valuation
from .resolving_fields import marking_splitting_field, tame_resolving_extension


# -----------------------------------------------------------------------------
# Equation-to-representation computations
# -----------------------------------------------------------------------------


def weil_deligne_from_superelliptic(v_K, f, n, *, verification='full',
                                   fallback=None, precision=60,
                                   maximum_precision=None, search_limit=100,
                                   root_choice=None):
    r"""Return the WD representation of the curve `y^n=f(x)`.

    INPUT:

    - ``v_K`` -- normalized `p`-adic valuation on the exact field ``QQ``;
    - ``f`` -- nonconstant univariate polynomial over that exact field;
    - ``n`` -- exact integer at least two, prime to `p`;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for the
      coordinator's auxiliary fixed fields;
    - ``fallback`` -- exact residual-factorization callable (default ``None``);
    - ``precision`` -- initial Magma precision (default 60);
    - ``maximum_precision`` -- maximum Galois construction precision
      (default ``None``, using the existing backend policy);
    - ``search_limit`` -- fixed-field generator search limit (default 100);
    - ``root_choice`` -- unramified-character root choice (default ``None``).

    OUTPUT: the existing pair ``(WD, metadata)``; intermediate geometry,
    normalized fibres and the resolving construction are in
    ``metadata['automatic']``. See :func:`weil_deligne_from_admissible_cover`.

    ASSUMPTIONS: ``f`` and ``n`` define a geometrically integral cover.
    This is checked by the gcd of ``n`` and all factor multiplicities.
    Repeated factors are permitted, since the curve is the smooth
    projective curve with this function field. Constant multipliers and
    multiplicities are preserved. The actual component residue inclusions
    must pass the common admissibility test; no geometric flag is supplied.

    ALGORITHM: form the exact equation using :func:`superelliptic_equation`
    and invoke the common general-equation path. Neither normalization nor
    resolving-field construction is duplicated for superelliptic curves.

    MATHEMATICAL JUSTIFICATION: the Kummer irreducibility criterion is
    explained in :func:`superelliptic_equation`. The remaining construction
    and its proof limitations are those of the general entry function.

    EXAMPLES::

        sage: from wd_representations_of_curves.automatic_covers import (
        ....:     weil_deligne_from_superelliptic)
        sage: R.<x> = QQ[]
        sage: weil_deligne_from_superelliptic(QQ.valuation(3), x+1, 3)
        Traceback (most recent call last):
        ...
        ValueError: n must be prime to the residue characteristic
    """
    equation = superelliptic_equation(v_K, f, n)
    return weil_deligne_from_admissible_cover(
        v_K, equation, verification=verification, fallback=fallback,
        precision=precision, maximum_precision=maximum_precision,
        search_limit=search_limit, root_choice=root_choice)


def weil_deligne_from_admissible_cover(v_K, equation, *, verification='full',
                                      fallback=None, precision=60,
                                      maximum_precision=None, search_limit=100,
                                      root_choice=None):
    r"""Return the WD representation from an admissible cover equation.

    INPUT:

    - ``v_K`` -- normalized `p`-adic valuation on ``QQ``;
    - ``equation`` -- univariate polynomial over the rational field
      `K(x)`, defining a geometrically integral cover;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for
      auxiliary fields queried during representation reconstruction;
    - ``fallback`` -- exact residual-factorization callable (default ``None``);
    - ``precision`` -- initial Magma precision (default 60);
    - ``maximum_precision`` -- maximum Galois precision (default ``None``);
    - ``search_limit`` -- fixed-field generator search limit (default 100);
    - ``root_choice`` -- unramified-character root choice (default ``None``).

    OUTPUT: ``(WD, metadata)`` with the ordinary coordinator fields and
    queries. ``metadata['automatic']`` retains the output of
    :func:`prepare_resolved_admissible_cover`. ``metadata['cover']`` records
    the original model, inclusion, components and branches with
    ``geometry='automatic_admissible'`` and ``geometry_status='checked'``.
    Here checked means the stated runtime criterion, whose proof TODOs
    remain recorded in the preparation, not an independent general
    semistability certificate. ``metadata['dimension_check']`` compares
    the WD dimension with twice the independent function-field genus.

    ASSUMPTIONS: the exact curve, residue-map admissibility and resolution
    checks in :func:`prepare_resolved_admissible_cover` must succeed.
    A failed check raises; it never switches to supplied geometry or
    candidate arithmetic. The splitting and resolving fields are always
    certified, even when candidate auxiliary-field queries are requested.

    ALGORITHM: construct the geometric input and resolving oracle, then
    invoke the existing Section 3 coordinator with valuations and branches
    on the original field over `K`. The rooted target and admissible
    pullback provide the full invariant orientation. In full mode, hand
    over the certified resolving field and its complete retained source
    normalization and branch lifts for the matching coordinator query.
    Candidate mode retains its separate auxiliary-field queries. Finally compare
    ``WD.dimension()`` with ``2*F_Y.genus()``.

    MATHEMATICAL JUSTIFICATION: preparation uses the admissible-cover
    criterion and tame resolution documented in :mod:`~.admissible_reduction`
    and :mod:`~.resolving_fields`. The unchanged coordinator reconstructs
    the two weights by [BDWZ2026]_, Section 3. Arithmetic certification,
    runtime geometry and the dimension plausibility check are distinct.

    EXAMPLES::

        sage: from wd_representations_of_curves.automatic_covers import (
        ....:     weil_deligne_from_admissible_cover)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: WD, data = weil_deligne_from_admissible_cover(  # optional - magma, long time
        ....:     QQ.valuation(5), y^2-x*(x-1))
        sage: WD.dimension(), data['cover']['geometry']  # optional - magma, long time
        (0, 'automatic_admissible')
    """
    if verification not in ('full', 'candidate'):
        raise ValueError("verification must be 'full' or 'candidate'")
    preparation = prepare_resolved_admissible_cover(
        v_K, equation, fallback=fallback, precision=precision,
        maximum_precision=maximum_precision, search_limit=search_limit)
    F = preparation['F_Y']
    components, branches = preparation['components'], preparation['branches']
    valuations = tuple(C.valuation_extension().valuation() for C in components)
    resolving = preparation['resolving']
    prepared = None
    if verification == 'full':
        fibre = preparation['resolved_fibre']
        prepared = dict(
            oracle=resolving['oracle'],
            context=resolving['oracle'].galois_context(), F=F,
            valuations=valuations, branches=branches,
            subgroup=resolving['subgroup'], field=resolving['field'],
            components=fibre['source_components'],
            lifted_branches=fibre['branches'])
    WD, metadata = weil_deligne_representation(
        (v_K.domain(), v_K), F, valuations, branches,
        resolving['oracle'], invariant_orientation=True,
        verification=verification, fallback=fallback, root_choice=root_choice,
        prepared_reduction=prepared)
    genus, dimension = F.genus(), WD.dimension()
    if dimension != 2*genus:
        raise AssertionError('bug in weil_deligne_from_admissible_cover: '
                             f'WD dimension {dimension} differs from twice '
                             f'the function-field genus {2*genus}')
    metadata['automatic'] = preparation
    metadata['cover'] = dict(
        inclusion=preparation['inclusion'], model=preparation['model'],
        components=components, branches=branches,
        geometry='automatic_admissible', geometry_status='checked',
        separates_branch_locus=True, target_check=preparation['target_check'])
    metadata['dimension_check'] = dict(genus=genus, dimension=dimension,
                                       passed=True)
    return WD, metadata


# -----------------------------------------------------------------------------
# Preparation without representation reconstruction
# -----------------------------------------------------------------------------


def prepare_resolved_admissible_cover(v_K, equation, *, fallback=None,
                                      precision=60, maximum_precision=None,
                                      search_limit=100):
    r"""Return an admissible normalization and its constructed resolving field.

    INPUT:

    - ``v_K`` -- normalized `p`-adic valuation on ``QQ``;
    - ``equation`` -- univariate cover equation over `\mathbb Q(x)`;
    - ``fallback`` -- exact residual-factorization callable (default ``None``);
    - ``precision`` -- initial Magma precision (default 60);
    - ``maximum_precision`` -- maximum Galois precision (default ``None``);
    - ``search_limit`` -- fixed-field generator search limit (default 100).

    OUTPUT: the dictionary from :func:`~.admissible_reduction.prepare_admissible_cover`,
    augmented by ``splitting`` (the marking-splitting field `L_0` and its
    provenance), ``initial_fibre`` (normalized base change to `L_0`),
    ``resolving`` (the final Galois field and oracle) and ``resolved_fibre``
    (the final normalized base change and resolution checks). No WD
    reconstruction is run. The original valuations and branches remain
    over `K`, and no embedding between independent exact presentations of
    the two local fields is presumed.

    ASSUMPTIONS: the branch-superset marking and every actual residue
    inclusion pass the geometry checks. The component multiplicity lcm
    over `L_0` must be prime to `p`; the final normalized target and source
    must be reduced, with separable residue inclusions. These are checked.
    This applies the documented admissible criterion, not a general claim
    that a normal reduced wild model is semistable.

    ALGORITHM: split the marking locally using a certified oracle, check
    target multiplicities over `L_0`, and take the lcm `m` of *source*
    multiplicities relative to `L_0`. Adjoin an `m`-th root of an exact
    uniformizer and take local Galois closure over the original `K`.
    For `m=1` keep the identical field and normalized fibre. Otherwise
    normalize again from the original valuations over the constructed
    field, and verify the resolution criteria.

    MATHEMATICAL JUSTIFICATION: the marking splitting field resolves the
    marked target by [BDWZ2026]_, Section 4, Proposition
    ``prop:marked_projective_line``. The subsequent tame ramification
    removes component multiplicities in the admissible situation. See
    :mod:`~.admissible_reduction` for the precise runtime criterion and
    remaining author TODO, and :mod:`~.resolving_fields` for containment
    and ramification checks.

    EXAMPLES::

        sage: from wd_representations_of_curves.automatic_covers import (
        ....:     prepare_resolved_admissible_cover)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: d = prepare_resolved_admissible_cover(  # optional - magma, long time
        ....:     QQ.valuation(5), y^2-x*(x-1))
        sage: d['initial_fibre']['m']  # optional - magma, long time
        1
    """
    if not callable(getattr(v_K, 'domain', None)):
        raise TypeError('v_K must be a valuation on an exact number field')
    if v_K.domain() is not QQ:
        raise NotImplementedError('automatic arithmetic currently requires K=QQ')
    options = dict(precision=precision, maximum_precision=maximum_precision,
                   search_limit=search_limit)
    preparation = prepare_admissible_cover(v_K, equation, fallback=fallback)
    splitting = marking_splitting_field(v_K, preparation['marking'], **options)
    initial = normalized_admissible_fibre(
        preparation, splitting['field'], fallback=fallback)
    if any(e != 1 for e in initial['target_multiplicities']):
        raise AssertionError('bug in prepare_resolved_admissible_cover: '
                             'the marking splitting field did not resolve '
                             'the target component multiplicities')
    m = initial['m']
    p = v_K.residue_field().characteristic()
    if m < 1 or m.gcd(p) != 1:
        raise ValueError('source multiplicities over the marking splitting '
                         f'field have lcm {m}, not positive and prime to {p}')
    resolving = tame_resolving_extension(splitting, m, **options)
    resolved = initial if m == 1 else normalized_admissible_fibre(
        preparation, resolving['field'], fallback=fallback)
    check_admissible_resolution(resolved)
    preparation.update(splitting=splitting, initial_fibre=initial,
                       resolving=resolving, resolved_fibre=resolved)
    return preparation


def superelliptic_equation(v_K, f, n):
    r"""Return the exact equation `y^n-f(x)` after checking its Kummer input.

    INPUT:

    - ``v_K`` -- normalized `p`-adic valuation of an exact number field `K`;
    - ``f`` -- nonconstant univariate polynomial over `K`;
    - ``n`` -- exact integer at least two and prime to `p`.

    OUTPUT: a polynomial in `K(x)[y]`, retaining ``f``'s multiplier,
    multiplicities and original rational coordinate. If that coordinate
    is named ``y``, the upper generator is named ``z``.

    ASSUMPTIONS: `K` has a unique place above `p`, with `v_K(p)=1`.
    The gcd of `n` and the multiplicities of the irreducible factors of
    `f` is one. Both conditions are checked. No smoothness assertion about
    the displayed affine equation is needed.

    ALGORITHM: factor ``f`` over its exact coefficient field to check the
    multiplicity gcd, then form the unchanged equation over `K(x)`.

    MATHEMATICAL JUSTIFICATION: over an algebraic closure of `K`, the
    multiplicities are the orders at the finite roots. The Kummer
    polynomial is irreducible precisely when their gcd together with `n`
    is one. The order at infinity is the negative degree and does not
    change this gcd. This is the same geometric-integrality convention
    used for superelliptic curves in MCLF; no MCLF code is imported.

    EXAMPLES::

        sage: from wd_representations_of_curves.automatic_covers import (
        ....:     superelliptic_equation)
        sage: R.<x> = QQ[]
        sage: superelliptic_equation(QQ.valuation(5), 3*x^2*(x-1)^3, 2)
        y^2 - 3*x^5 + 9*x^4 - 9*x^3 + 3*x^2
        sage: superelliptic_equation(QQ.valuation(5), 2*x^2, 2)
        Traceback (most recent call last):
        ...
        ValueError: y^n=f(x) must be geometrically integral
    """
    if not callable(getattr(v_K, 'domain', None)):
        raise TypeError('v_K must be a valuation on an exact number field')
    _check_constant_valuation(v_K)
    if not isinstance(f, Polynomial) or f.base_ring() is not v_K.domain():
        raise TypeError('f must be a univariate polynomial over the domain of v_K')
    if isinstance(n, bool) or not isinstance(n, (int, Integer)):
        raise TypeError('n must be an exact integer')
    n = ZZ(n)
    if n < 2:
        raise ValueError('n must be at least two')
    if n.gcd(v_K.residue_field().characteristic()) != 1:
        raise ValueError('n must be prime to the residue characteristic')
    if f.degree() < 1:
        raise ValueError('f must be nonconstant')
    if gcd([n] + [e for _, e in f.factor()]) != 1:
        raise ValueError('y^n=f(x) must be geometrically integral')
    X = FunctionField(v_K.domain(), f.parent().variable_name())
    R = PolynomialRing(X, 'y' if X.variable_name() != 'y' else 'z')
    return R.gen()**n-X(f)
