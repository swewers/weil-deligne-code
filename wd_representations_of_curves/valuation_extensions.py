r"""Constant extensions of type-II valuations
==========================================

Let `K` be a number field with a nonarchimedean valuation `v_K`, and
let `F/K` be a regular function field of one variable. A valuation of
type II on `F` extends `v_K` and has residue transcendence degree one.
For a finite extension `(M,v_M)/(K,v_K)`, the extensions of a supplied
type-II valuation `v_Y` to `FM`, with restriction `v_M` to `M`, describe
the components of normalized base change; see Section 3.1 of the
manuscript. Values retain their normalization over `K`, even when
`M/K` is ramified. The residue fields need not have constant field
equal to the residue field of `M`.

IMPLEMENTATION:

``extend_component_valuation`` uses the presentation
`F=K(x)[y]/(f)` and extends constants first, obtaining `M(x)[y]/(f)`. Rational
`F=K(x)` is allowed as well. Number fields and
their inclusions must be exact, with the specified inclusion supported
by Sage coercion. Both exact fields have a unique place above `p`,
with valuations normalized by `v(p)=1`. An extension of their completions
need not be given by an embedding of these particular exact fields.
Requiring such an embedding is a limitation of this implementation;
we do not construct exact models realizing a prescribed local embedding.
For `K=\mathbb Q` the inclusion is automatic.
The polynomial and its constant extension must be
irreducible. Regularity is a hypothesis for the geometric interpretation;
the operation checks irreducibility, not geometric irreducibility.
Sage must also support valuation extension for the chosen number-field
presentations. A registered coercion between two absolute number fields
does not by itself provide that operation; relative number-field
presentations over the exact base can use the native route. Exact
factorization may still be unavailable for an algebraic function field
over a relative number field. Such a failure is reported without
disabling Sage's proof checks.

The restriction to `K(x)` must be finite inductive in the original
coordinate or a pure scaling of it. Both maps of a scaling and any
integral change of the upper generator are retained. Enumerating its
complete fibre in `F` and separating that
fibre by Mac Lane keys identifies restrictions to `F`; arbitrary probe
agreement alone is not used. Integral changes of the upper generator
are retained with inverses. Unsupported presentations, incomplete
identification, or unavailable exact factorization raise an exception.

Relative ramification indices are indices of value groups. Residue
degrees follow by transitivity through `K(x)`. For the lower constant
extension, the exact rational residue map contributes its degree as
well as the constant-field degree; this matters for fractional discs
and for splitting non-linear keys. Native limit valuations refine on
demand. The residual factorization service is scoped to each operation;
an optional backend must be passed explicitly as ``fallback``.
Run these operations serially: temporary instance hooks affect shared
Sage coefficient parents for the duration of an operation.

``ComponentValuationExtension`` retains the native valuation, field
maps, restriction evidence and the supplied local field model. Its
evaluation, reduction and lifting methods also scope the repair.
Residue parents are returned exactly as Sage constructs them; the
separate :mod:`~wd_representations_of_curves.residue_fields` module normalizes
them with explicit maps.
Arithmetic exactness does not certify a candidate fixed field's
identification with a subgroup.
The optional :mod:`~wd_representations_of_curves.covers` adapter also uses this
record for extensions
along a finite cover over the original constants, recording the cover
inclusion and complete native fibre instead of constant-base-change data.

EXAMPLES::

    sage: from wd_representations_of_curves.valuation_extensions import (
    ....:     extend_component_valuation)
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: F.<y> = X.extension(y^2 - (2 + 5*x))
    sage: vX = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    sage: vY = vX.extension(F)
    sage: M.<a> = NumberField(polygen(QQ)^2 - 2)
    sage: extensions = extend_component_valuation(vY, M, M.valuation(5))
    sage: [(w.ramification_index(), w.residue_degree()) for w in extensions]
    [(1, 1), (1, 1)]
    sage: w = extensions[0]
    sage: w
    Component valuation extension with ramification index 1 and residue degree 1
    sage: w.restriction(F) is vY
    True
    sage: u = w.embedding(F)(F.gen())
    sage: w.reduce(w.lift(w.reduce(u))) == w.reduce(u)
    True
"""

from sage.all import QQ, ZZ
from sage.categories.number_fields import NumberFields
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)
from sage.rings.function_field.valuation import (
    FunctionFieldMappedValuation_base, FunctionFieldExtensionMappedValuation,
)
from sage.misc.cachefunc import cached_function
from sage.rings.valuation.valuation_space import DiscretePseudoValuationSpace
from sage.rings.valuation.inductive_valuation import FiniteInductiveValuation

from .local_fields import LocalFieldModel, _check_constant_valuation
from .residual_factorization import MacLaneFactorization


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def function_field_valuation_extensions(v, F):
    r"""Return all extensions of a rational component valuation to ``F``.

    INPUT:

    - ``v`` -- a finite inductive valuation on `K(x)`, possibly transported
      by pure coordinate scalings fixing `K`
    - ``F`` -- a simple cover field over `K(x)`, or a rational constant
      extension `M(x)` with the canonical inclusion

    OUTPUT: Sage valuations on the original field ``F``, retaining both
    directions of every coordinate change, including integral changes of
    the cover generator. The upper mapped adapter also transports its
    rational restriction; Sage 10.8's native factory only accepts upper
    coordinate maps fixing the lower field.

    ASSUMPTIONS: the cover polynomial is irreducible and the valuation is
    of type II. The caller checks irreducibility, restrictions and the
    degree sum. Coordinate maps must be inverse pure scalings of the same
    rational field; other mapped presentations are unsupported.

    ALGORITHM: transport all cover coefficients to the integral lower
    coordinate, extend there by Sage's complete Mac Lane fibre, then pull
    back each valuation. Sage makes the upper equation monic integral
    when necessary and retains its inverse maps. For a constant extension,
    extend the underlying valuation and both lower coordinate maps.

    MATHEMATICAL JUSTIFICATION: field isomorphisms induce bijections of
    extension fibres. Pullback preserves value groups and residue fields;
    reduction and lifting use the two inverse maps. This is exact transport,
    not approximation by values on a list of probes.

    EXAMPLES::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     function_field_valuation_extensions,
        ....:     function_field_valuation_restriction)
        sage: X.<x> = FunctionField(QQ)
        sage: u = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: v = X.valuation((u, X.hom([x/5]), X.hom([5*x])))
        sage: R.<y> = X[]
        sage: F = X.extension(y^2-x, 'y')
        sage: w, = function_field_valuation_extensions(v, F)
        sage: w(F(x)), w(F.gen())
        (-1, -1/2)
        sage: function_field_valuation_restriction(w, X) == v
        True
        sage: w.reduce(w.lift(w.residue_field().gen())) == w.residue_field().gen()
        True
    """
    X = v.domain()
    if not isinstance(X, RationalFunctionField):
        raise TypeError('v must have a rational function field as domain')
    if F is X:
        return [v]
    if not isinstance(v, FunctionFieldMappedValuation_base):
        if not isinstance(getattr(v, '_base_valuation', None),
                          FiniteInductiveValuation):
            raise NotImplementedError('finite inductive source valuations required')
        if isinstance(F, RationalFunctionField):
            return constant_extensions_of_rational_valuation(v, F)
        return v.extensions(F)
    u = v._base_valuation
    x = X.gen()
    try:
        a = X.constant_base_field()(v._to_base(x)/x)
    except (TypeError, ValueError):
        raise NotImplementedError(
            'only pure coordinate scalings are supported') from None
    if (not a or u.domain() is not X or v._from_base(x) != x/a
            or any(v._to_base(X(c)) != X(c)
                   for c in X.constant_base_field().gens())):
        raise NotImplementedError('coordinate maps must be inverse scalings fixing K')
    if isinstance(F, RationalFunctionField):
        if not F.has_coerce_map_from(X):
            raise NotImplementedError('a canonical constant inclusion is required')
        forward, backward = F.hom([F(a)*F.gen()]), F.hom([F.gen()/F(a)])
        return [F.valuation((w, forward, backward))
                for w in function_field_valuation_extensions(u, F)]
    if F.base_field() is not X:
        raise NotImplementedError('a simple cover over the same field is required')
    g = F.polynomial()
    h = g.parent()([v._to_base(c) for c in g])
    E = X.extension(h, F.variable_names())
    forward = F.hom([E.gen()], base_morphism=v._to_base)
    backward = E.hom([F.gen()], base_morphism=v._from_base)
    return [transport_function_field_valuation(w, forward, backward)
            for w in function_field_valuation_extensions(u, E)]


@cached_function
def transport_function_field_valuation(v, forward, backward):
    r"""Return the pullback of ``v`` through a cover coordinate isomorphism.

    INPUT:

    - ``v`` -- a valuation on a simple function field `E/K(x)`
    - ``forward`` -- an isomorphism `F\to E` of simple function fields
    - ``backward`` -- its inverse

    OUTPUT: a Sage mapped valuation on `F`, with evaluation, reduction,
    lifting and restriction in the original coordinates. Identical data
    return the identical valuation, as required by Sage's valuation equality.

    ASSUMPTIONS: the maps fix constants and scale the rational coordinate.
    Their inverse relations are checked on both field generators. This
    adapter is used for the pure scalings in
    :func:`function_field_valuation_extensions`.

    ALGORITHM: use Sage's mapped-valuation implementation with its rational
    restriction transported as well. The native factory rejects changes
    of the lower coordinate; a unique instance supplies that missing case.

    MATHEMATICAL JUSTIFICATION: composition with a field isomorphism
    transports a valuation and its residue maps. The inverse transports
    residue lifts and uniformizers back to `F`.

    EXAMPLES: :func:`function_field_valuation_extensions` exercises both
    lower scaling and the induced upper integral-generator change::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     function_field_valuation_extensions)
        sage: X.<x> = FunctionField(QQ)
        sage: u = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: v = X.valuation((u, X.hom([x/5]), X.hom([5*x])))
        sage: R.<y> = X[]
        sage: F = X.extension(y^2-x, 'y')
        sage: w, = function_field_valuation_extensions(v, F)
        sage: w.restriction(X) == v
        True
    """
    F, E = forward.domain(), forward.codomain()
    if (v.domain() is not E or backward.domain() is not E
            or backward.codomain() is not F):
        raise ValueError('valuation and coordinate-map domains must agree')
    if (F.base_field() is not E.base_field()
            or isinstance(F, RationalFunctionField)):
        raise NotImplementedError('simple fields over the same base are required')
    X = F.base_field()
    try:
        a = X.constant_base_field()(X(forward(F(X.gen())))/X.gen())
    except (TypeError, ValueError):
        raise NotImplementedError(
            'the lower coordinate map must be a scaling') from None
    if not a:
        raise ValueError('the lower coordinate scale must be nonzero')
    for z in (F.gen(), F(X.gen()), *map(F, X.constant_base_field().gens())):
        if backward(forward(z)) != z:
            raise ValueError('coordinate maps must be inverse')
    for z in (E.gen(), E(X.gen()), *map(E, X.constant_base_field().gens())):
        if forward(backward(z)) != z:
            raise ValueError('coordinate maps must be inverse')
    if any(forward(F(c)) != E(c) for c in X.constant_base_field().gens()):
        raise ValueError('coordinate maps must fix constants')
    parent = DiscretePseudoValuationSpace(F)
    return parent.__make_element_class__(_MappedCoverValuation)(
        parent, v, forward, backward)


def constant_extensions_of_rational_valuation(v, F):
    r"""Return the complete constant-extension fibre of a component on `K(x)`.

    INPUT:

    - ``v`` -- a native finite inductive component valuation on `K(x)`
    - ``F`` -- a rational constant extension `M(x)` with canonical inclusion

    OUTPUT: valuations on ``F`` above ``v`` and the unique place of `M`.
    Coordinate scalings are handled by
    :func:`function_field_valuation_extensions` before this operation.

    ASSUMPTIONS: the finite inductive presentation lies above Gauss and
    its last key is monic integral over `K`. The fields have characteristic
    zero, with unique places above the residue characteristic, as in
    :func:`extend_component_valuation`. These conditions are checked.
    Constant extensions retain the normalization on `K`, hence the same
    threshold. No resolution or semistability is asserted.

    ALGORITHM: write the component as the boundary of `D(phi,mu)` using
    its last key and level. For each constant place, compute the complete
    Mac Lane root approximants of ``phi`` to at least that level, then
    truncate each augmentation path at value ``mu`` on ``phi``. Remove
    equal boundary valuations. Gauss extends by extending its constants.

    MATHEMATICAL JUSTIFICATION: after extending constants, the discoid
    splits into the discs containing the roots of ``phi``. Every boundary
    lies on a root path, and the first boundary at ``phi``-value ``mu``
    restricts to the original discoid boundary. The complete root fibre
    exhausts these paths;
    several roots may give the same boundary. This uses the discoid
    interpretation of inductive valuations in [MCLF2026]_ and the exact
    path interpolation in
    :func:`~.models_of_projective_line.valuation_on_augmentation_path`.
    In contrast, a single equivalence-factor augmentation can cross a
    Newton breakpoint, and need not give the requested value on ``phi``.
    TODO: Include this constant-extension argument in a future MCLF book
    revision. The caller additionally checks residue maps and degree sums.

    EXAMPLES::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     constant_extensions_of_rational_valuation)
        sage: X.<x> = FunctionField(QQ)
        sage: G = GaussValuation(X._ring, QQ.valuation(2))
        sage: h = X._ring(x^2+14*x+11)
        sage: v = X.valuation(G.augmentation(X._ring(x+1), 1/2).augmentation(h, 3))
        sage: K.<a> = NumberField(polygen(QQ)^2-2)
        sage: F = FunctionField(K, 'x')
        sage: ws = constant_extensions_of_rational_valuation(v, F)
        sage: all(w(F(h)) == 3 for w in ws)
        True
    """
    from sage.all import GaussValuation
    from .models_of_projective_line import valuation_on_augmentation_path

    X = v.domain()
    if (not isinstance(X, RationalFunctionField)
            or not isinstance(F, RationalFunctionField)
            or not F.has_coerce_map_from(X)):
        raise TypeError('a canonical rational constant extension is required')
    u = getattr(v, '_base_valuation', None)
    if not isinstance(u, FiniteInductiveValuation):
        raise NotImplementedError('an unmapped finite inductive valuation is required')
    if F is X:
        return [v]
    if u(X._ring.gen()) < 0:
        raise NotImplementedError(
            'the unwrapped valuation must lie above Gauss; '
            'use a pure scaled coordinate presentation')
    vK = v.restriction(X.constant_base_field())
    _check_constant_valuation(vK)
    places = vK.extensions(F.constant_base_field())
    for w in places:
        _check_constant_valuation(w)
    if u.is_gauss_valuation():
        return [F.valuation(GaussValuation(F._ring, w)) for w in places]
    phi, mu = F._ring(u.phi()), u.mu()
    results = []
    for w in places:
        G = GaussValuation(F._ring, w)
        if not phi.is_monic() or G(phi) < 0:
            raise NotImplementedError('the final key must be monic integral')
        for endpoint in w.mac_lane_approximants(
                phi, required_precision=mu, require_incomparability=True):
            if endpoint(phi) < mu:
                raise AssertionError(
                    'bug in constant_extensions_of_rational_valuation: '
                    'a root path does not reach the supplied level')
            boundary = valuation_on_augmentation_path(endpoint, phi, mu)
            if any(boundary(F._ring(b.phi())) != u(b.phi())
                   for b in u.augmentation_chain() if not b.is_gauss_valuation()):
                raise AssertionError(
                    'bug in constant_extensions_of_rational_valuation: '
                    'a boundary has the wrong key values')
            if not any(boundary <= b and b <= boundary for b in results):
                results.append(boundary)
    return [F.valuation(b) for b in results]


def function_field_valuation_restriction(v, X):
    r"""Return a restriction with the actual lower coordinate map.

    INPUT:

    - ``v`` -- a native component valuation, possibly mapped
    - ``X`` -- its domain, constant subfield, or rational base field

    OUTPUT: the restriction to ``X`` along the canonical inclusion.

    ASSUMPTIONS: an upper mapped presentation has inverse coordinate maps
    fixing constants and scaling the same rational base. These are checked
    when constructed by :func:`transport_function_field_valuation`.

    ALGORITHM: for an upper mapped valuation, restrict both isomorphisms
    to the rational base and transport the underlying restriction.
    Identity lower maps and constants use the underlying restriction.
    Other restrictions use Sage's native operation.

    MATHEMATICAL JUSTIFICATION: restriction of `u\circ\phi` equals
    restriction of `u` composed with the restriction of `\phi`. This
    corrects Sage 10.8's assumption that an upper coordinate change fixes
    the rational base. No comparison of finitely many values is used.

    EXAMPLES::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     function_field_valuation_restriction)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: function_field_valuation_restriction(v, QQ)
        5-adic valuation
    """
    F = v.domain()
    if X is F:
        return v
    if (isinstance(v, FunctionFieldMappedValuation_base)
            and not isinstance(F, RationalFunctionField)
            and X is F.base_field()):
        E = v._base_valuation.domain()
        Y = E.base_field()
        lower = function_field_valuation_restriction(v._base_valuation, Y)
        forward = X.hom([Y(v._to_base(F(X.gen())))])
        backward = Y.hom([X(v._from_base(E(Y.gen())))])
        if X is Y and forward(X.gen()) == X.gen():
            return lower
        return X.valuation((lower, forward, backward))
    return v.restriction(X)


def extend_component_valuation(vY, M, vM=None, *, base_embedding=None,
                               fallback=None):
    r"""Return all extensions of ``vY`` compatible with ``vM``.

    INPUT:

    - ``vY`` -- type-II valuation on a rational or simple Sage function
      field `F/K(x)`, finite inductive in a pure scaled lower coordinate;
    - ``M`` -- exact number field or ``LocalFieldModel``/``FixedFieldResult``;
    - ``vM`` -- chosen valuation of `M` (default ``None``, read from a model);
    - ``base_embedding`` -- exact inclusion `K\to M` (default ``None``,
      using Sage coercion); a supplied inclusion must agree with that coercion;
    - ``fallback`` -- exact residual-factorization callable (default ``None``).

    OUTPUT:

    A list of ``ComponentValuationExtension`` objects, with the same
    exact parent `FM`, the four field maps and relative `e,f` over
    ``vY``. The original valuation and any supplied field model are
    retained by identity. There is no claim of a canonical ordering.

    ASSUMPTIONS:

    For the geometric interpretation, `F/K` is regular. The operation checks
    irreducibility of the defining equation and its constant extension, not
    geometric irreducibility or semistability. The valuations extend the same
    normalized valuation of `K`; uniqueness of the places of `K` and `M`
    above `p` is checked. Any supplied candidate field retains its
    conditional fixed-field identification.

    ALGORITHM:

    Compute the complete source fibre over `K(x)` and a separating
    family of keys. Enumerate all lower extensions to `M(x)`, retain
    those restricting to ``vM``, and extend each through `f`. The
    separating family identifies each upper restriction. Compute
    residue degrees by the tower formula, and check that the sum of
    `ef` is the local degree of `M/K`. This is an additional consistency
    check; completeness comes from the extension fibres constructed by
    :func:`function_field_valuation_extensions`.
    No second tower or final residue normalization is constructed.

    EXAMPLES:

    A ramified constant extension keeps `v(5)=1`::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     extend_component_valuation)
        sage: from wd_representations_of_curves.local_fields import LocalFieldModel
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: R.<a> = QQ[]
        sage: model = LocalFieldModel(5, a^2-5)
        sage: w, = extend_component_valuation(v, model)
        sage: w(5), w.value_group().gen(), w.field_model() is model
        (1, 1/2, True)

    MATHEMATICAL JUSTIFICATION:

    Components under normalization correspond to extensions of their
    valuations ([Rueth2014]_, Proposition 5.2; [MCLF2026]_, Proposition 2.19).
    Normalized base change uses the same construction after extending
    constants ([MCLF2026]_, Proposition 3.2). Complete native fibres and
    :func:`separating_family_of_valuations` identify the restriction.
    Value-group indices and residue degrees multiply in towers; the lower
    residue contribution is :func:`rational_residue_extension_degree`.

    Correctness uses the exact native extension and factorization contracts
    and the supplied regularity hypothesis. The degree sum is a consistency
    check, not a certificate of semistability or fixed-field identification.
    """
    model = M if isinstance(M, LocalFieldModel) else None
    if model is not None:
        if vM is not None:
            raise ValueError('a field model already specifies its valuation')
        M, vM = model.number_field(), model.valuation()
    if not (M is QQ or M in NumberFields()) or not M.is_exact():
        raise TypeError('M must be an exact number field or QQ')
    if vM is None or vM.domain() is not M:
        raise ValueError('vM must have domain M')
    F = vY.domain()
    X = F if isinstance(F, RationalFunctionField) else F.base_field()
    if not isinstance(X, RationalFunctionField):
        raise NotImplementedError('a rational or simple function field is required')
    K = X.constant_base_field()
    if not (K is QQ or K in NumberFields()):
        raise TypeError('the constant field must be a number field or QQ')
    inclusion = M.coerce_map_from(K)
    if inclusion is None:
        raise NotImplementedError('the constant inclusion must support coercion')
    if base_embedding is not None:
        if (base_embedding.domain() is not K
                or base_embedding.codomain() is not M
                or any(base_embedding(g) != inclusion(g) for g in K.gens())):
            raise ValueError('base embedding differs from the constant inclusion')
    vX = vY if F is X else function_field_valuation_restriction(vY, X)
    vK = vX.restriction(K)
    if vM.restriction(K) != vK:
        raise ValueError('constant valuations have different restrictions to K')
    _check_constant_valuation(vK)
    _check_constant_valuation(vM)
    repair = MacLaneFactorization(fallback=fallback)

    def compute():
        _rational_residue(vX)  # Also checks the type-II hypothesis.
        if F is not X and not F.polynomial().is_irreducible():
            raise ValueError('the source equation must be irreducible')
        source = [vY] if F is X else function_field_valuation_extensions(vX, F)
        if vY not in source:
            raise ValueError('vY is not in the native complete source fibre')
        family, signatures = separating_family_of_valuations(source)
        index = source.index(vY)
        constant_extension = F.extension_constant_field(M)
        E = constant_extension.top()
        MX = E if F is X else E.base_field()
        if E is not MX and not E.polynomial().is_irreducible():
            raise ValueError('the constant extension equation must be irreducible')
        f_map = constant_extension.defining_morphism()
        maps = {F: f_map, M: E.coerce_map_from(M),
                X: E.coerce_map_from(X), MX: E.coerce_map_from(MX)}
        if any(m is None for m in maps.values()):
            raise NotImplementedError('missing exact constant-extension map')
        lower_fibre = function_field_valuation_extensions(vX, MX)
        results = []
        source_f = 1 if F is X else _limit_data(vY)[0]._initial_approximation.F()
        for lower in lower_fibre:
            if lower.restriction(M) != vM:
                continue
            lower_f = rational_residue_extension_degree(vX, lower, MX.coerce_map_from(X))
            upper = ([lower] if E is MX else
                     function_field_valuation_extensions(lower, E))
            for w in upper:
                signature = tuple(w(f_map(h)) for h in family)
                if signature not in signatures:
                    raise ArithmeticError('restriction absent from complete fibre')
                if signatures.index(signature) != index:
                    continue
                upper_f = (1 if E is MX else
                           _limit_data(w)[0]._initial_approximation.F())
                e = _positive_integer(vY.value_group().gen()
                                      / w.value_group().gen())
                f = _positive_integer(QQ(upper_f)*lower_f/source_f)
                evidence = dict(source_fibre=tuple(source), family=family,
                                signatures=signatures, index=index,
                                lower=lower, lower_residue_degree=lower_f)
                results.append(ComponentValuationExtension(
                    w, vY, vM, maps, e, f, evidence, model, repair))
        local_degree = (vK.value_group().gen()/vM.value_group().gen()
                        * _finite_degree(vM.residue_field(), vK.residue_field()))
        if sum(w.ramification_index()*w.residue_degree()
               for w in results) != local_degree:
            raise ArithmeticError('extension degrees do not exhaust local degree')
        return results

    return repair.run(compute)


def separating_family_of_valuations(source):
    r"""Distinguish a finite family of native extensions by exact key values.

    INPUT:

    - ``source`` -- a list or tuple of distinct native valuations on one
      function field, with transported Mac Lane limit presentations.

    OUTPUT: ``(family, signatures)``, both tuples. The first contains field
    elements; ``signatures[i]`` is their tuple of values under ``source[i]``.
    Empty and singleton inputs have an empty separating family.

    ASSUMPTIONS:

    To identify restrictions among all extensions of a lower valuation,
    ``source`` must be its complete fibre. This is supplied by native
    extension enumeration, not checked here. All values use the same
    normalization. Unsupported presentations or keys that fail to separate
    raise ``NotImplementedError``.

    ALGORITHM:

    Transport keys from the initial augmentation chains of all members to
    the common field. Only if these do not separate the family, try keys
    from the current chains. Keep a key if it separates previously equal
    signatures; stop when all signatures differ. Evaluate the limit
    valuations exactly, refining them as necessary, rather than evaluating
    finite approximants. Trying all initial chains first avoids repeatedly
    refining current keys when the initial keys already suffice.

    MATHEMATICAL JUSTIFICATION:

    Distinct signatures distinguish members of the supplied finite set.
    This does not test equality with an arbitrary valuation outside that set.
    Mac Lane extension theory is discussed in [Rueth2014]_, Section 4.7.

    PROOF STATUS:

    Separation is checked by exact values. No assertion that the available
    keys always suffice is needed: failure is reported explicitly.

    EXAMPLES::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     separating_family_of_valuations)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: separating_family_of_valuations([v])
        ((), ((),))

    Three distinct residue roots give a separating family::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     function_field_valuation_extensions)
        sage: R.<y> = X[]
        sage: F = X.extension(y*(y-1)*(y-2)-5*x, 'y')
        sage: source = function_field_valuation_extensions(v, F)
        sage: family, signatures = separating_family_of_valuations(source)
        sage: len(source), len(set(signatures))
        (3, 3)
        sage: signatures == tuple(tuple(w(h) for h in family) for w in source)
        True
    """
    signatures = [() for v in source]
    family = []
    if len(source) > 1:
        for attribute in ('_initial_approximation', '_approximation'):
            for v in source:
                limit, maps = _limit_data(v)
                approx = getattr(limit, attribute)
                for u in approx.augmentation_chain():
                    if u.is_gauss_valuation():
                        continue
                    h = u.phi()
                    for transport in reversed(maps):
                        h = transport(h)
                    new = [s + (w(h),) for s, w in zip(signatures, source)]
                    if len(set(new)) > len(set(signatures)):
                        family.append(h)
                        signatures = new
                    if len(set(signatures)) == len(source):
                        return tuple(family), tuple(signatures)
        raise NotImplementedError('Mac Lane keys do not separate complete fibre')
    return tuple(family), tuple(signatures)


def rational_residue_extension_degree(v, w, inclusion):
    r"""Return the degree of a specified embedding of rational residue fields.

    INPUT:

    - ``v``, ``w`` -- valuations with rational residue fields over finite
      fields, in native function-field or univariate fraction presentations;
    - ``inclusion`` -- exact field embedding with ``w(inclusion(f)) == v(f)``.

    OUTPUT: the positive integer residue degree, including inseparability
    and the extension of finite constants.

    ASSUMPTIONS:

    Compatibility of the valuations with ``inclusion`` is supplied. The
    rational residue presentations and finite constants are checked; a
    constant image of the residue coordinate is rejected.

    ALGORITHM:

    Lift the source residue coordinate, apply ``inclusion``, then reduce.
    Multiply the degree of the resulting rational function (the maximum of
    its coprime numerator and denominator degrees) by the constant degree.

    MATHEMATICAL JUSTIFICATION:

    For a nonconstant rational function `h(t)` over `l`, the extension
    `l(t)/l(h)` has this degree, including its inseparable part. For finite
    `l/k`, the tower `k(h) < l(h) < l(t)` multiplies it by `[l:k]`.
    Compatibility makes the residue map independent of the chosen lift.

    PROOF STATUS: the rational-map degree formula and the tower law apply;
    this operation does not establish compatibility for arbitrary inputs.

    EXAMPLES::

        sage: from wd_representations_of_curves.valuation_extensions import (
        ....:     rational_residue_extension_degree)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: rational_residue_extension_degree(v, v, X.hom(x^2))
        2
    """
    C, k = _rational_residue(v)
    D, l = _rational_residue(w)
    image = w.reduce(inclusion(v.lift(C.gen())))
    degree = max(image.numerator().degree(), image.denominator().degree())
    return _positive_integer(degree*_finite_degree(l, k))


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class _MappedCoverValuation(FunctionFieldExtensionMappedValuation):
    """Sage adapter for a lower coordinate change; constructed above."""

    def restriction(self, ring):
        if ring is self.domain().base_field():
            return function_field_valuation_restriction(self, ring)
        return super().restriction(ring)


class ComponentValuationExtension:
    r"""An extension of a component valuation with its exact field maps.

    Obtain these objects from :func:`extend_component_valuation` for
    constant base change, or from :func:`covers.cover_components
    <wd_representations_of_curves.covers.cover_components>` for a
    finite cover over the original constant field.
    Evaluation and reduction use Sage's native limit refinement with
    scoped residual factorization. They neither change normalization nor
    replace a limit valuation by one finite approximation.

    The constructor retains the native valuation, original valuations,
    embeddings, relative indices, restriction evidence, optional field
    model, and scoped factorization service supplied by those functions.
    It does not independently certify caller-constructed data.

    INPUT:

    - ``valuation`` -- native valuation on the target field;
    - ``source`` -- original component valuation;
    - ``constant`` -- valuation of the target constant field;
    - ``maps`` -- dictionary of exact embeddings, keyed by source fields;
    - ``e`` -- relative ramification index;
    - ``f`` -- relative residue degree;
    - ``evidence`` -- dictionary of complete-fibre and restriction data;
    - ``model`` -- supplied local-field model, or ``None``;
    - ``repair`` -- scoped ``MacLaneFactorization`` service.

    OUTPUT: a record retaining these objects, with evaluation, reduction,
    lifting and access to the recorded embeddings. Obtain it from the
    extension functions; the constructor does not validate arbitrary data.
    """

    def __init__(self, valuation, source, constant, maps, e, f, evidence,
                 model, repair):
        self._valuation, self._source, self._constant = valuation, source, constant
        self._maps, self._e, self._f = maps, e, f
        self._evidence, self._model, self._repair = evidence, model, repair

    def domain(self):
        """Return the exact target field (`FM` or the cover field `F_Y`)."""
        return self._valuation.domain()

    def valuation(self):
        """Return Sage's native valuation; direct calls have no repair scope."""
        return self._valuation

    def source_valuation(self):
        """Return the identical supplied component valuation on `F`."""
        return self._source

    def embedding(self, field):
        """Return a recorded source, constant or rational subfield embedding."""
        return self._maps[field]

    def restriction(self, field):
        """Return the verified restriction along a recorded field embedding."""
        if field is self._source.domain():
            return self._source
        if field is self._constant.domain():
            return self._constant
        lower = self._evidence['lower']
        if field is lower.domain():
            return lower
        if field in self._maps:
            return self._source.restriction(field)
        raise ValueError('no restriction recorded for this field')

    def ramification_index(self):
        """Return the value-group index over the supplied component valuation."""
        return self._e

    def residue_degree(self):
        """Return the full residue degree over the supplied component valuation."""
        return self._f

    def value_group(self):
        """Return the value group with its original normalization over `K`."""
        return self._valuation.value_group()

    def uniformizer(self):
        """Return an exact element of least positive value, when Sage supports it."""
        return self._repair.run(self._valuation.uniformizer)

    def __call__(self, element):
        """Evaluate a target element exactly, refining the native limit as needed."""
        return self._repair.run(lambda: self._valuation(self.domain()(element)))

    def residue_field(self):
        """Return the original residue parent; see :mod:`~wd_representations_of_curves.residue_fields` for models."""
        return self._repair.run(self._valuation.residue_field)

    def reduce(self, element):
        r"""Reduce an integral target element in the native residue parent.

        INPUT:

        - ``element`` -- an element of the target function field, of nonnegative
          valuation.

        OUTPUT: its residue class. Elements of negative value are rejected.

        ALGORITHM: native exact reduction, including any necessary limit
        refinement and residual factorization. This is a residue map on
        the valuation ring, not a homomorphism on the whole target field.

        EXAMPLES: see the module example for a unit reduction and lift.
        """
        def compute():
            u = self.domain()(element)
            if self._valuation(u) < 0:
                raise ValueError('only integral elements can be reduced')
            return self._valuation.reduce(u)
        return self._repair.run(compute)

    def lift(self, element):
        r"""Lift a native residue element to the target valuation ring.

        INPUT:

        - ``element`` -- an element of the residue field returned by this
          object.

        OUTPUT: an integral representative, whose reduction is the input.

        ALGORITHM: Sage's exact lift, using the recorded generator changes
        and scoped residual factorization. A lift is a section of reduction,
        not a field homomorphism into characteristic zero.

        EXAMPLES: see the module example for ``reduce(lift(a)) == a``.
        """
        return self._repair.run(lambda: self._valuation.lift(element))

    def generator_changes(self):
        """Return source/target pairs of generator maps and their inverses."""
        return dict(source=_generator_changes(self._source),
                    target=_generator_changes(self._valuation))

    def restriction_certificate(self):
        """Return extension evidence (a copy), distinguishing cover fibres."""
        return dict(self._evidence)

    def field_model(self):
        """Return the identical supplied local model, or ``None`` for raw data."""
        return self._model

    def field_verification(self):
        """Return inherited 'candidate'/'full' status, or 'supplied' for raw models."""
        if hasattr(self._model, 'verification'):
            return self._model.verification()
        return 'supplied'

    def __repr__(self):
        """Describe the stored relative indices without refining valuations."""
        return (f"Component valuation extension with ramification index "
                f"{self._e} and residue degree {self._f}")


# -----------------------------------------------------------------------------
# Helpers, including the small Sage 10.8 limit-valuation adapter
# -----------------------------------------------------------------------------


def _limit_data(v):
    """Unwrap a native limit, retaining maps that transport its keys back."""
    maps = []
    while not hasattr(v, '_initial_approximation'):
        if not hasattr(v, '_from_base_domain'):
            raise NotImplementedError('unsupported native valuation presentation')
        maps.append(v._from_base_domain)
        v = v._base_valuation
    return v, maps


def _generator_changes(v):
    changes = []
    while hasattr(v, '_base_valuation'):
        if hasattr(v, '_to_base') and hasattr(v, '_from_base'):
            changes.append((v._to_base, v._from_base))
        v = v._base_valuation
    return tuple(changes)


def _rational_residue(v):
    C = v.residue_field()
    if isinstance(C, RationalFunctionField):
        k = C.constant_base_field()
    elif C.is_field() and hasattr(C, 'ring') and C.ring().ngens() == 1:
        k = C.ring().base_ring()
    else:
        raise NotImplementedError('a rational lower residue field is required')
    if not k.is_finite():
        raise ValueError('a type-II valuation over a finite residue field is required')
    return C, k


def _finite_degree(l, k):
    """Degree of a specified inclusion of finite fields, from cardinalities."""
    return ZZ(l.cardinality()).log(ZZ(k.cardinality()))


def _positive_integer(n):
    if n not in ZZ or n <= 0:
        raise ArithmeticError('a computed extension degree is not a positive integer')
    return ZZ(n)
