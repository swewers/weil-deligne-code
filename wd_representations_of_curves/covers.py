r"""Finite covers and their normalized models
=========================================

Let `K` be a local field of characteristic zero and let
`\varphi:Y\to X=\mathbb P^1_K` be a finite, generically etale cover
of smooth, projective, absolutely irreducible curves. A model `\mathcal X`
is specified by its component valuations `V(\mathcal X)`. Its normalization
`\mathcal Y` in `F_Y` has as components **all** extensions of those
valuations to `F_Y`. The inclusions of their residue function fields
describe the map on normalized reduced special fibres.

Suppose that `\mathcal X` separates the branch locus, that a supplied
Galois extension `L/K` makes `\mathcal X_L` phi-semistable, and that its
dual graph has an invariant orientation for the full
`G=\operatorname{Gal}(L^{\mathrm{nr}}/K)` action. Under Assumption
``ass:phi`` of Section 4 of the manuscript, Corollary ``cor:cover_graph``
then gives smooth geometric components of `\mathcal Y_L`, an induced
invariant orientation, and

.. MATH::

    B^+_{Y,K}=\overline\varphi_K^{-1}(B^+_{X,K}).

This is an inverse image of **closed points**, without multiplicities.
Assumption ``ass:phi`` requires a geometric Galois closure of order prime
to the residue characteristic `p`, degree at most `p`, or a Galois cover.
Successful valuation computations do not establish these hypotheses.

Alternatively the caller may explicitly supply the geometry of the
normalization: smooth geometric components after resolution, and the
inverse image above as its outgoing branches with a full invariant
orientation. This route does not require branch separation. Degree `p`
alone does not imply these assertions. They remain supplied hypotheses,
independently of arithmetic fixed-field verification.

IMPLEMENTATION:

``cover_components`` constructs the normalization over the original `K`,
using exact Sage valuation extensions, coordinate transport and the
existing residue-field normalization. ``ComponentValuationExtension`` records the
cover inclusion and its restrictions; it represents no constant base
change here. ``lift_outgoing_branches`` applies the common closed-point
fibre calculation to these cover-induced residue maps. Thus the native
point valuations, inverse coordinate maps and finite constant embeddings
remain available, including for subsequent constant extensions.

``weil_deligne_representation_of_cover`` accepts a
:class:`~.models_of_projective_line.ModelOfProjectiveLine`, verifies its
centered potential semistability and computes the outgoing branches for
its selected root. It passes the normalized cover data to the core
coordinator. The cover hypotheses and resolving extension remain supplied;
verification of the target model does not establish them.
The exact base `K` is a number field with a unique `p`-adic place,
representing its completion. Normalization in the cover takes place over
this fixed base. The cover inclusion
must be the canonical inclusion into a simple function field over
`K(x)` (or the identity). Pure coordinate scalings of component valuations
are supported, including negative values on the original `x` and
nonintegral cover generators. Both inverse maps are retained. Other cover
presentations remain unsupported. The existing native
point-extension route and place-based fallback handle residue inclusions
with changed coordinates; see :mod:`~wd_representations_of_curves.reduction`
for Sage 10.8 limitations.
The complete adapter subsequently makes constant extensions through the
coordinator. The exact-embedding requirement and the restriction of the
supplied Galois oracle to `\mathbb Q_p` are explained in
:mod:`~wd_representations_of_curves.compute`.

EXAMPLES:

For `y^2=x^2-25` over `\mathbb Q_5`, take the Gauss component and the
disc `v(x)=1`. The two branch points `x=\pm5` specialize to distinct
smooth points `t=\pm1` on the inner component, where `t=x/5`.
The outer component has two preimages, with `y=\pm x` in reduction;
the inner component has equation `z^2=t^2-1`, where `z=y/5`.
All three are rational. The two points at infinity on the inner conic
join it to the two outer components. Orienting the source edge from
the outer to the inner component gives the one outgoing point `x=0`.
Its inverse image has two rational points, one on each outer component::

    sage: from wd_representations_of_curves.covers import cover_components
    sage: from wd_representations_of_curves.reduction import lift_outgoing_branches
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: F.<y> = X.extension(y^2-x^2+25)
    sage: g = GaussValuation(X._ring, QQ.valuation(5))
    sage: v0 = X.valuation(g)
    sage: v1 = X.valuation(g.augmentation(X._ring.gen(), 1))
    sage: cs = cover_components(F.coerce_map_from(X), [v0, v1])
    sage: len(cs), [C.genus() for C in cs]
    (3, [0, 0, 0])
    sage: D = v0.residue_field()
    sage: bs = lift_outgoing_branches([(v0, D.valuation(D.gen()))], cs)
    sage: [b.absolute_degree() for b in bs]
    [1, 1]

The resulting dual graph is a tree, so both weights vanish. The complete
adapter call is demonstrated in ``examples/finite_covers.py``. That script
also checks the good-reduction elliptic double cover with empty branches.
"""

from sage.categories.number_fields import NumberFields
from sage.categories.function_fields import FunctionFields
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)

from .compute import weil_deligne_representation
from .local_fields import _check_constant_valuation
from .models_of_projective_line import ModelOfProjectiveLine
from .reduction import lift_outgoing_branches
from .residual_factorization import MacLaneFactorization
from .residue_fields import ComponentResidueField
from .valuation_extensions import (
    ComponentValuationExtension, _limit_data, _positive_integer,
    _rational_residue, function_field_valuation_extensions,
    function_field_valuation_restriction,
)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def weil_deligne_representation_of_cover(
        base, inclusion, model, galois_data, *,
        cover_hypothesis, geometry, separates_branch_locus,
        verification='full', fallback=None,
        root_choice=None):
    r"""Compute the Weil--Deligne representation from supplied cover data.

    INPUT:

    - ``base`` -- pair `(K,v_K)` specifying the exact number field and its
      unique `p`-adic valuation, normalized by `v_K(p)=1`;
    - ``inclusion`` -- canonical Sage inclusion `K(x)\to F_Y`,
      or identity;
    - ``model`` -- :class:`~.models_of_projective_line.ModelOfProjectiveLine`
      on the source `K(x)`; its centered potential semistability
      is checked and its outgoing branches are computed;
    - ``galois_data`` -- arithmetic oracle for the supplied resolving field, as in
      :func:`~.compute.weil_deligne_representation`;
    - ``cover_hypothesis`` -- required string ``'degree_at_most_p'``,
      ``'tame_galois_closure'`` or ``'galois'``;
    - ``geometry`` -- required assertion ``'branch_separating'`` or
      ``'supplied'``, with the meanings specified below;
    - ``separates_branch_locus`` -- ``True`` for the branch-separating
      route; ``True``, ``False`` or ``None`` (not required) for supplied
      geometry;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'``, passed to
      the core coordinator;
    - ``fallback`` -- exact residual-factorization callable (default ``None``);
    - ``root_choice`` -- exact root-selection callable (default ``None``),
      passed to the common Weil reconstruction. This is unrelated to the
      model's ``root_valuation``.

    OUTPUT:

    ``(WD, metadata)`` as in the core coordinator, with an additional
    ``'cover'`` dictionary retaining the original inclusion, target model,
    components, lifted branches, target check and geometric assertions.
    Its ``'geometry_status'`` is always ``'supplied'``; ``'geometry'``
    records the selected route. ``metadata['verification']`` concerns only
    arithmetic fixed-field identification. The separate ``'dimension_check'``
    records ``genus``, ``dimension`` and ``passed``. A dimension other than
    twice the independently computed function-field genus raises
    ``ValueError``; agreement is only a consistency check.

    ASSUMPTIONS:

    The cover is finite and generically etale between smooth projective,
    absolutely irreducible curves. Selecting ``geometry='branch_separating'``
    asserts that the target separates the branch locus, including smooth
    specialization and etale closure, and becomes phi-semistable over the
    supplied resolving field `L`, as in Section 4. Branch separation must
    also be explicitly recorded as ``True``.

    Selecting ``geometry='supplied'`` instead asserts that `L` resolves
    the normalization with smooth geometric components, and that pullbacks
    of the selected target branches are exactly its outgoing branches,
    giving an orientation invariant under the full Galois action. The
    caller supplies these facts even when branch separation is false or
    not required. No failed check switches routes automatically.

    Assumption ``ass:phi`` is asserted through ``cover_hypothesis``: the
    cover degree is at most `p`, its geometric Galois closure has order prime
    to `p`, or the cover is Galois. Only the degree inequality is checked;
    it alone does not establish the supplied branch geometry.

    The adapter checks the target model, presentations, component restrictions
    and residue maps. This does not certify phi-semistability over `L`,
    branch-locus separation or semistability of the normalized cover.
    Full auxiliary-field certification does not establish these geometric
    assumptions. Noncanonical inclusions need unsupported valuation transport.

    ALGORITHM:

    Check the rooted model and compute its outgoing branches over `K`.
    Normalize it in the finite cover, take the set-theoretic inverse image
    of outgoing points, and invoke the unchanged Section 3 coordinator
    on `F_Y,V(\mathcal Y),B^+_{Y,K}`. All component valuations are over
    the original `K`. The subsequent constant extensions, certification,
    arithmetic Frobenius conventions and reconstruction are those of the core
    coordinator. Finally compare the dimension with twice ``F_Y.genus()``.

    EXAMPLES:

    The module introduction justifies the assertions for this model::

        sage: from wd_representations_of_curves.covers import (
        ....:     weil_deligne_representation_of_cover)
        sage: from wd_representations_of_curves.galois_data import LocalGaloisData
        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     ModelOfProjectiveLine)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: F = X.extension(y^2-x^2+25, 'y')
        sage: base = (QQ, QQ.valuation(5))
        sage: g = GaussValuation(X._ring, base[1])
        sage: model = ModelOfProjectiveLine(
        ....:     [X.valuation(g), X.valuation(g.augmentation(X._ring.gen(), 1))])
        sage: i = F.coerce_map_from(X)
        sage: t = PolynomialRing(QQ, 't').gen()
        sage: oracle = LocalGaloisData(5, t)  # optional - magma
        sage: WD, data = weil_deligne_representation_of_cover(  # optional - magma
        ....:     base, i, model, oracle, cover_hypothesis='degree_at_most_p',
        ....:     geometry='branch_separating', separates_branch_locus=True)
        sage: WD.dimension(), data['verification']  # optional - magma
        (0, 'full')

    MATHEMATICAL JUSTIFICATION:

    [BDWZ2026]_, Section 4, Corollary ``cor:cover_graph``, supplies the
    outgoing-branch interpretation in the branch-separating route. In the
    supplied route that interpretation is a caller hypothesis, not a
    conclusion of the corollary. Normalization and closed-point pullback
    themselves do not need either geometric assertion.
    The model algorithms retain the author TODOs documented in
    :mod:`~.models_of_projective_line`. This adapter does not independently
    establish those claims or the supplied geometric hypotheses.
    """
    if geometry not in ('branch_separating', 'supplied'):
        raise ValueError("geometry must be 'branch_separating' or 'supplied'")
    if (separates_branch_locus is not None
            and type(separates_branch_locus) is not bool):
        raise TypeError('separates_branch_locus must be a boolean or None')
    if geometry == 'branch_separating' and separates_branch_locus is not True:
        raise ValueError('separates_branch_locus must be asserted as True '
                         'for branch_separating geometry')
    if cover_hypothesis not in ('degree_at_most_p', 'tame_galois_closure',
                                'galois'):
        raise ValueError('select a stated cover_hypothesis from ass:phi')
    if not isinstance(model, ModelOfProjectiveLine):
        raise TypeError('model must be a ModelOfProjectiveLine')
    K, vK = base
    if K not in NumberFields():
        raise NotImplementedError('the exact base must be a number field')
    if vK.domain() is not K:
        raise ValueError('the base valuation must have domain K')
    _check_constant_valuation(vK)
    X, F = _cover_fields(inclusion)
    if X.constant_base_field() is not K:
        raise ValueError('the cover source must have constant base K')
    if model.function_field() is not X:
        raise ValueError('the target model must have the source function field')
    degree = 1 if F is X else F.degree()
    if (cover_hypothesis == 'degree_at_most_p'
            and degree > vK.residue_field().characteristic()):
        raise ValueError('the cover degree exceeds the residue characteristic')
    valuations = model.valuations()
    if any(v.domain() is not X or v.restriction(K) != vK
           for v in valuations):
        raise ValueError('source components must extend the supplied base')
    target_check = model.check()
    branches = model.outgoing_branches()
    components = cover_components(inclusion, valuations, fallback=fallback)
    lifted = lift_outgoing_branches(branches, components)
    WD, metadata = weil_deligne_representation(
        base, F, [C.valuation_extension().valuation() for C in components],
        lifted, galois_data, invariant_orientation=True,
        verification=verification, fallback=fallback, root_choice=root_choice)
    genus, dimension = F.genus(), WD.dimension()
    if dimension != 2*genus:
        raise ValueError('supplied cover geometry gives WD dimension '
                         f'{dimension}, but twice the function-field genus '
                         f'is {2*genus}')
    metadata['dimension_check'] = dict(genus=genus, dimension=dimension,
                                       passed=True)
    metadata['cover'] = dict(inclusion=inclusion, model=model, components=components,
                             branches=lifted, cover_hypothesis=cover_hypothesis,
                             geometry=geometry, geometry_status='supplied',
                             separates_branch_locus=separates_branch_locus,
                             target_check=target_check)
    return WD, metadata


def cover_components(inclusion, valuations, *, fallback=None):
    r"""Normalize a supplied model in a finite cover, over the original base.

    INPUT:

    - ``inclusion`` -- canonical inclusion from `K(x)` into a simple
      Sage function field over it, or the identity;
    - ``valuations`` -- nonempty iterable of type-II valuations on the
      original source field, finite inductive in a pure scaled coordinate;
    - ``fallback`` -- exact residual-factorization callable (default ``None``).

    OUTPUT: all ``ComponentResidueField`` objects over the source model.
    Each retains a ``ComponentValuationExtension`` with the source
    valuation, cover embedding, relative ramification and residue degrees,
    extended valuation and exact residue maps. Its restriction
    evidence has ``kind='cover'`` and the complete extension fibre.
    No auxiliary field is introduced; field status is ``'supplied'``.
    Repeated source valuations are removed. No semistability is asserted.

    ASSUMPTIONS: the source valuations are type II over one supported
    exact constant pair. Irreducibility and these restrictions are checked;
    no geometric semistability hypothesis is needed for normalization.

    ALGORITHM: for each source use
    :func:`~.valuation_extensions.function_field_valuation_extensions`
    within the existing scoped factorization service. Retain every extension,
    verify its restriction and the degree sum
    `\sum e_w f_w=[F_Y:K(x)]`,
    and normalize its residue field using
    :mod:`~wd_representations_of_curves.residue_fields`. Construct the
    induced residue map by lift--embed--reduce, including the finite
    constant generator. This is a cover normalization, not constant base
    change. Unsupported Sage extension presentations raise an error.

    EXAMPLES::

        sage: from wd_representations_of_curves.covers import cover_components
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: C, = cover_components(X.coerce_map_from(X), [v])
        sage: C.genus(), C.valuation_extension().residue_degree()
        (0, 1)

    MATHEMATICAL JUSTIFICATION:

    Normalization components correspond to the complete extension fibre
    of the source valuation ([Rueth2014]_, Proposition 5.2;
    [MCLF2026]_, Proposition 2.19). Native exact extension and residue
    operations supply the maps and relative indices. This does not imply
    potential semistability of the cover model.
    """
    X, F = _cover_fields(inclusion)
    sources = tuple(dict.fromkeys(valuations))
    if not sources:
        raise ValueError('a nonempty set of source component valuations is required')
    if any(v.domain() is not X for v in sources):
        raise ValueError('source component valuations must have domain K(x)')
    K = X.constant_base_field()
    vK = sources[0].restriction(K)
    _check_constant_valuation(vK)
    for v in sources:
        if v.restriction(K) != vK:
            raise ValueError('source valuations must have one constant restriction')
    repair = MacLaneFactorization(fallback=fallback)

    def normalize():
        if F is not X and not F.polynomial().is_irreducible():
            raise ValueError('the cover equation must be irreducible')
        components = []
        for v in sources:
            _rational_residue(v)
            fibre = tuple(function_field_valuation_extensions(v, F))
            extensions = []
            for w in fibre:
                if function_field_valuation_restriction(w, X) != v:
                    raise ArithmeticError('cover valuation has wrong restriction')
                e = _positive_integer(v.value_group().gen()
                                      / w.value_group().gen())
                f = (1 if F is X else
                     _positive_integer(
                         _limit_data(w)[0]._initial_approximation.F()))
                evidence = dict(kind='cover', lower=v, extensions=fibre)
                maps = {X: inclusion, K: F.coerce_map_from(K)}
                extension = ComponentValuationExtension(
                    w, v, vK, maps, e, f, evidence, None, repair)
                extensions.append(extension)
                C = ComponentResidueField(extension, fallback=fallback)
                C.constant_base_field_embedding()
                C.residue_embedding(X)
                components.append(C)
            degree = 1 if F is X else F.degree()
            if sum(w.ramification_index()*w.residue_degree()
                   for w in extensions) != degree:
                raise ArithmeticError('cover extensions do not exhaust the degree')
        return tuple(components)

    return repair.run(normalize)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _cover_fields(inclusion):
    """Require the exact presentation supported by native valuation extension."""
    X, F = inclusion.domain(), inclusion.codomain()
    if (not isinstance(X, RationalFunctionField)
            or X.constant_base_field() not in NumberFields()):
        raise NotImplementedError('the cover source must be K(x) over a number field')
    if F not in FunctionFields():
        raise TypeError('the cover target must be a Sage function field')
    if F is not X and F.base_field() is not X:
        raise NotImplementedError('a simple cover over the identical source is required')
    canonical = F.coerce_map_from(X)
    generators = (X.gen(), *X.constant_base_field().gens())
    if canonical is None or any(inclusion(X(a)) != canonical(X(a))
                                for a in generators):
        raise NotImplementedError('the cover inclusion must be canonical')
    return X, F
