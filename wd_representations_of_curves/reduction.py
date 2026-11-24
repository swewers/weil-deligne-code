r"""Models of curves and arithmetic special fibres
==============================================

Let `K` be a nonarchimedean local field and `Y/K` a smooth, projective,
absolutely irreducible curve with function field `F_Y`. A *model* of `Y`
is a flat, proper, normal scheme over the valuation ring of `K`, with
generic fibre `Y`. Its irreducible special-fibre components determine
valuations of type II on `F_Y`: they extend the valuation of `K` and have
residue fields of transcendence degree one over its residue field.
The finite set of these valuations determines the model; see Section 3.1
of the manuscript.

The normalization of the reduced special fibre is the disjoint union of
the smooth projective curves with function fields given by the residue
fields of the component valuations. A closed point on this normalization
is described by a pair `(v,\bar v)`: a component valuation and a valuation
on its residue function field. This is the description of branches used
in Section 3.1 of the manuscript.

For a finite extension `M/K`, normalized base change is described by
extending the component valuations to `F_YM`; the corresponding residue
fields describe the induced maps between normalized special fibres.
Outgoing-branch points lift by extending the residue valuations; see
Sections 3.2 and 3.4 of the manuscript. Arithmetic components may have
nontrivial constant fields, and intermediate models need not be semistable.
The same closed-point fibre calculation applies to the residue maps
induced by a finite cover; :mod:`~wd_representations_of_curves.covers` supplies
these maps over the original
base under the hypotheses of Section 4, Corollary ``cor:cover_graph``.

IMPLEMENTATION:

``base_change_components`` returns the arithmetic components of the
normalized reduced special fibre after a specified exact constant
extension. Its input is a nonempty collection of component valuations
on one rational or simple function field, with the hypotheses of
``extend_component_valuation``. The exact number fields represent their
completions at their unique `p`-adic places. Constant extension requires
an embedding of the chosen exact fields supported by Sage coercion;
an abstract local extension alone is not sufficient for this operation.
See :mod:`~wd_representations_of_curves.valuation_extensions` for this
presentation requirement. No semistability test is required.
Repeated source valuations are removed using Sage valuation equality;
distinct restrictions give disjoint extension fibres. Constants are extended
before the upper function-field generator;
the complete native extension fibre identifies each restriction. Alternative
presentations without specified
transport maps remain outside the supported input interface.

The result is a tuple of existing ``ComponentResidueField`` objects.
Each retains the identical valuation-extension record, with complete-fibre
evidence,
exact field embeddings, relative indices and any candidate/full
fixed-field provenance. The original, lower and constant residue
inclusions are constructed using
:mod:`~wd_representations_of_curves.residue_fields` and retained
with both coordinate maps. The component's ``constant_base_field()``
is a native model of `k_M`, with its explicit embedding; it is neither
asserted to be the presentation's constant base nor the full constants.

All valuation and residue operations retain their scoped exact
factorization service. A backend is passed explicitly as ``fallback``;
there is no hidden Magma or MCLF import. An unramified extension can preserve or
split
an arithmetic component. Its stored residue model and reduction maps
can be reused, but the same number of components cannot be assumed.

The returned objects supply full constant fields, geometric
connectedness and genera through the methods in
:mod:`~wd_representations_of_curves.residue_fields`.
The same objects supply exact projective point counts and Frobenius-fixed
geometric
component counts, all evaluated on request. ``normalized_fibre_counts``
sums these counts over a collection with the same exact constant field
and chosen place. The counts refer to the disjoint normalization; nodes
are not reidentified.

``lift_outgoing_branches`` takes the supplied pairs `(v,\bar v)` and
these components. It transports the source point through the retained
residue coordinates and computes its entire inverse image along each
recorded inclusion. Sage's native valuation extensions are used when
its coercion agrees with that inclusion and the source coordinates.
For other inclusions a local compatibility fallback identifies the
source point by its prime ideal. Zeros of a pulled-back uniformizer
contain the fibre; positivity on the ideal's generators selects exactly
that fibre, also for inseparable inclusions. Sage's mapped valuation
constructor cannot generally transport valuations back from a compatible
extension presentation with a different base field.
The returned ``LiftedBranch`` objects retain the source, component, maps
and native point valuations. Each arithmetic closed point appears once,
regardless of ramification or its number of geometric points.

For an arithmetic point `Q`, ``absolute_degree`` is
`d_Q=[\kappa(Q):k_M]`, using the specified constant inclusion followed
by reduction. It includes the full component constants exactly once.
The geometric points form one Frobenius orbit of length `d_Q`, giving
`d_Q` fixed points for the `a`-th power if `d_Q\mid a`, and zero otherwise.
``reduction_degrees`` returns the component and branch orbit-length
lists required by the existing weight-zero reconstruction.
``frobenius_fixed_counts`` counts their fixed geometric points. Over the
Frobenius-query fields of Section 3.4, whose remaining inertia is trivial,
the branch count minus the component count plus one is the trace on
`W_0`, assuming connectedness and no edge inversions under the full
Galois action (Lemma ``lem:graph_character``). The coordinator in
:mod:`~wd_representations_of_curves.compute` supplies these queries to both
weights; they infer no graph.

EXAMPLES:

An arithmetic component with extra constants splits under an unramified
quadratic extension. The source valuation need only be supplied once::

    sage: from wd_representations_of_curves.reduction import (
    ....:     base_change_components)
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: F.<y> = X.extension(y^2 - (2 + 5*x))
    sage: vX = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    sage: v = vX.extension(F)
    sage: M.<a> = NumberField(polygen(QQ)^2 - 2)
    sage: components = base_change_components([v, v], M, M.valuation(5))
    sage: len(components)
    2
    sage: C = components[0]
    sage: w = C.valuation_extension()
    sage: w.restriction(F) is v
    True
    sage: C.constant_base_field().cardinality()
    25
    sage: C.constant_base_field_embedding().codomain() is C.function_field()
    True
    sage: z = C.reduce(w.embedding(F)(y))
    sage: C.reduce(C.lift(z)) == z and z^2 == 2
    True
    sage: from wd_representations_of_curves.reduction import (
    ....:     lift_outgoing_branches)
    sage: D = C.residue_embedding(F).domain()
    sage: B = D.rational_function_field()
    sage: bar_v = B.valuation(B.gen()).extension(D)
    sage: branches = lift_outgoing_branches([(v, bar_v)], components)
    sage: len(branches)
    2
    sage: branches[0]
    Lifted outgoing branch at Place ...
    sage: all(b.valuation()(b.residue_embedding()(D(B.gen()))) == 1
    ....:     for b in branches)
    True

The valuation description of normalization and base change is given in
[MCLF2026]_, Propositions 2.19 and 3.2. The geometric count formulas used
here are [BDWZ2026]_, Lemmas 3.19--3.21.
"""

from sage.all import Hom, ZZ
from sage.rings.morphism import RingHomomorphism_im_gens
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)
from sage.rings.valuation.valuation import DiscretePseudoValuation

from .residue_fields import ComponentResidueField, _positive_degree
from .residual_factorization import _generators
from .valuation_extensions import extend_component_valuation


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def reduction_degrees(components, branches):
    r"""Return the two degree lists used by the weight-zero reconstruction.

    INPUT:

    - ``components`` -- the complete nonempty arithmetic component tuple
      from :func:`base_change_components`, over one exact field and place;
    - ``branches`` -- the supplied outgoing branches lifted to these
      components by :func:`lift_outgoing_branches`.

    OUTPUT: ``(component_degrees, branch_degrees)`` as lists of exact
    integers. The entries are `[k_C:k_M]` and `[\kappa(Q):k_M]`, where
    `k_C` is the full constant field of a component. Each arithmetic
    component or closed point occurs once; repeated entries are ignored.
    A branch degree already includes the component's constant degree.

    ALGORITHM: use the retained finite-field inclusions to compute the
    two kinds of degree. These are the Frobenius orbit lengths on
    geometric vertices and outgoing branches (Section 3.4, Lemma
    ``lem:branch_orbits``). The lists have exactly the contract used by
    ``weight_zero_inertia_character`` and ``weight_zero_representation``.
    No graph, orientation or fixed-field identification is certified.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import (
        ....:     base_change_components, lift_outgoing_branches,
        ....:     reduction_degrees, frobenius_fixed_counts)
        sage: X.<x> = FunctionField(QQ)
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
        sage: R.<a> = QQ[]
        sage: M = NumberField(a^2-2, 'a')
        sage: D = v.residue_field()
        sage: branch = (v, D.valuation(D.gen()^3+D.gen()+1))
        sage: cs = base_change_components([v], M, M.valuation(5))
        sage: bs = lift_outgoing_branches([branch], cs)
        sage: reduction_degrees(cs, bs)
        ([1], [3])
        sage: [frobenius_fixed_counts(cs, bs, a) for a in [1, 3]]
        [(1, 0), (1, 3)]
    """
    components = tuple(components)
    if not components:
        raise ValueError('a nonempty collection of components is required')
    if any(not isinstance(C, ComponentResidueField) for C in components):
        raise TypeError('expected ComponentResidueField objects')
    w = components[0].valuation_extension()
    M = w.domain().constant_base_field()
    vM = w.restriction(M)
    seen, component_degrees = set(), []
    for C in components:
        w = C.valuation_extension()
        if (w.domain().constant_base_field() is not M
                or w.restriction(M) != vM):
            raise ValueError('components must have the same exact field and place')
        if w.valuation() not in seen:
            seen.add(w.valuation())
            component_degrees.append(C.field_of_constants_degree())
    seen, branch_degrees = set(), []
    for b in branches:
        if not isinstance(b, LiftedBranch):
            raise TypeError('expected LiftedBranch objects')
        if b.component() not in components:
            raise ValueError('branch component is not in the supplied collection')
        key = (b.component().valuation_extension().valuation(), b.place())
        if key not in seen:
            seen.add(key)
            branch_degrees.append(b.absolute_degree())
    return component_degrees, branch_degrees


def frobenius_fixed_counts(components, branches, a=1):
    r"""Count geometric vertices and outgoing branches fixed by Frobenius.

    INPUT:

    - ``components`` -- iterable of ``ComponentResidueField`` objects, as in
      :func:`reduction_degrees`;
    - ``branches`` -- iterable of ``LiftedBranch`` objects on those components;
    - ``a`` -- positive exact integer (default 1), relative to `k_M`.

    OUTPUT: the numbers of geometric components and outgoing branches
    fixed by the `a`-th arithmetic Frobenius power over `k_M`.
    Geometric Frobenius gives the same fixed counts. If `J` is the
    remaining inertia over `M`, these are counts on `V/J` and `E/J`.

    ALGORITHM: an orbit of length `d` contributes `d` if `d\mid a`
    and zero otherwise. For the positive-degree oracle's fields `M`,
    `J=1`, so the second count minus the first plus one is
    `\operatorname{Tr}(g^a|W_0)`, under the manuscript's connectedness
    and full no-edge-inversion hypotheses. These remain caller
    assertions. For general `J` the graph formula concerns `W_0^J`.
    For weight one use :func:`normalized_fibre_counts` instead.

    EXAMPLES: see :func:`reduction_degrees` for a nonrational branch.
    """
    a = _positive_degree(a)
    return tuple(sum((d for d in degrees if a % d == 0), ZZ.zero())
                 for degrees in reduction_degrees(components, branches))


def lift_outgoing_branches(branches, components):
    r"""Lift outgoing points along the recorded maps of normalized fibres.

    INPUT:

    - ``branches`` -- iterable of pairs `(v,\bar v)` supplied as
      `B^+_{Y,K}`. Here `v` is an original component valuation and
      `\bar v` is a nontrivial discrete valuation on its raw residue
      field, or on the identical native source model retained by the
      target components. For a further base change, entries may instead
      be earlier ``LiftedBranch`` objects; their retained target
      coordinates then specify the source point without a new choice;
    - ``components`` -- the complete nonempty tuple returned by
      :func:`base_change_components` for the supplied model and `M/K`,
      or by :func:`covers.cover_components
      <wd_representations_of_curves.covers.cover_components>` for a finite
      cover over `K`.
      Completeness of a caller-selected subcollection is not checked.

    OUTPUT:

    A tuple of :class:`LiftedBranch` objects, one for each arithmetic
    closed point above the supplied branches on each target component.
    Repeated inputs representing the same point are counted once,
    retaining the first source pair. No orientation or branch set is
    inferred. Fixed-field verification status remains on the identical
    component object; lifting does not strengthen it.

    ALGORITHM:

    Use ``bar_v.extensions(E)`` if the source coordinates and recorded
    inclusion agree with Sage's coercion, checking the field maps on all
    generators. If that route is unavailable, use the following local
    compatibility fallback. Compatible extension presentations alone do
    not remove Sage's restrictions on transporting native valuations
    between different base fields; the reproducible comparisons are in
    the branch-lifting tests.

    For each compatible component, transport a source uniformizer into
    its native source-residue model. Among its zeros identify the source
    point by positivity on the generators of its prime ideal. Pull back
    along the recorded residue inclusion and apply the same ideal test
    to all zeros, including infinity. This computes a set-theoretic
    fibre even for an inseparable inclusion; divisor multiplicities do
    not create repeated points. Recover native valuations from the
    target places, scaling each so that its restriction is exactly
    `\bar v`. The ideal test identifies the restriction as a place;
    the uniformizer fixes its normalization. This is an exact test on
    ideal generators, not comparison on arbitrary sample functions.

    All computations use the component's existing scoped factorization
    service. Unsupported Sage place/valuation computations raise an
    error, without silently omitting points. No finite constant-field
    embedding is changed. See Section 3.4, Remark
    ``rem:computational_input`` of the manuscript for constant base change,
    and Section 4, Corollary ``cor:cover_graph`` for finite covers. In the
    latter case the recorded residue maps are induced by the cover, and
    the outgoing-branch interpretation requires the corollary's hypotheses.

    EXAMPLES: the module example lifts one source point to two arithmetic
    components. Splitting, nonrational points, ramification, infinity and
    inseparable inclusions are demonstrated in the branch-lifting tests.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The fibre of a closed point is the set of extensions of its residue
    valuation. Where native extension does not support the specified
    inclusion, :func:`closed_point_fibre` constructs the same set by its
    centre criterion, with the same normalization. Its public argument
    and prospective book treatment apply here. The supplied points must
    already be the outgoing branches; this operation does not identify
    a graph or certify an orientation.
    """
    components = tuple(components)
    if not components:
        raise ValueError('a nonempty collection of components is required')
    if any(not isinstance(C, ComponentResidueField) for C in components):
        raise TypeError('expected ComponentResidueField objects')
    first = components[0].valuation_extension()
    F, E = first.source_valuation().domain(), first.domain()
    M = E.constant_base_field()
    vM = first.restriction(M)
    for C in components:
        w = C.valuation_extension()
        if (w.source_valuation().domain() is not F or w.domain() is not E
                or w.restriction(M) != vM):
            raise ValueError('components must have the same source, target '
                             'and chosen constant place')
    result, seen = [], set()
    for branch in branches:
        v, bar_v = _branch_valuations(branch)
        if (not isinstance(bar_v, DiscretePseudoValuation)
                or not bar_v.is_discrete_valuation() or bar_v.is_trivial()):
            raise ValueError('a nontrivial discrete branch valuation is required')
        compatible = [C for C in components
                      if C.valuation_extension().source_valuation() == v]
        if not compatible:
            raise ValueError('no component lies above the supplied source')
        for C in compatible:
            lifts = C._repair.run(lambda: _lift_branch(branch, C))
            for lift in lifts:
                key = (C.valuation_extension().valuation(), lift.place())
                if key not in seen:
                    seen.add(key)
                    result.append(lift)
    return tuple(result)


def normalized_fibre_counts(components, a=1):
    r"""Count fixed geometric components and rational points of a normalization.

    INPUT:

    - ``components`` -- nonempty iterable of ``ComponentResidueField``
      objects, as returned by :func:`base_change_components`, over one
      exact constant field `M` with the same chosen valuation;
    - ``a`` -- positive exact integer (default one), relative to
      `q=|k_M|`.

    OUTPUT: ``(c_a, P_a)`` as exact integers. The first counts geometric
    components fixed by the `a`-th Frobenius power. The second counts
    rational points over `\mathbb F_{q^a}` on the disjoint union of
    smooth projective normalized components, including infinity.
    Each supplied entry represents one arithmetic component.

    ALGORITHM: sum the component queries, which use their full constants
    and retained embeddings. Equal residue cardinalities alone do not
    identify the arithmetic bases; check the exact field and place.
    Arithmetic component degrees and genera remain available as
    ``[(C.field_of_constants_degree(), C.genus()) for C in components]``.
    With these pairs and ``P_a``, the existing
    ``weight_one_frobenius_trace(q, pairs, P_a, a)`` gives the arithmetic
    trace; `(1+q^a)c_a-P_a` is the geometric trace. No reconstruction
    engine or graph incidence is supplied by this query.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import (
        ....:     base_change_components, normalized_fibre_counts)
        sage: X.<x> = FunctionField(QQ)
        sage: R.<y> = X[]
        sage: F = X.extension(y^2-2-5*x, 'y')
        sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5))).extension(F)
        sage: cs = base_change_components([v], QQ, QQ.valuation(5))
        sage: normalized_fibre_counts(cs, 1), normalized_fibre_counts(cs, 2)
        ((0, 0), (2, 52))
    """
    a = _positive_degree(a)
    components = tuple(components)
    if not components:
        raise ValueError('a nonempty collection of components is required')
    if any(not isinstance(C, ComponentResidueField) for C in components):
        raise TypeError('expected ComponentResidueField objects')
    w = components[0].valuation_extension()
    M = w.domain().constant_base_field()
    vM = w.restriction(M)
    for C in components:
        w = C.valuation_extension()
        if (w.domain().constant_base_field() is not M
                or w.restriction(M) != vM):
            raise ValueError(
                'components must have the same exact field and place')
    c = sum((C.frobenius_component_count(a) for C in components), ZZ.zero())
    points = sum((C.number_of_rational_points(a) for C in components), ZZ.zero())
    return c, points


def base_change_components(valuations, M, vM=None, *, base_embedding=None,
                          fallback=None):
    r"""Return all arithmetic components after normalized constant base change.

    INPUT:

    - ``valuations`` -- nonempty iterable of native type-II valuations on
      the identical rational or simple function field `F/K`;
    - ``M`` -- exact number field or ``LocalFieldModel``/``FixedFieldResult``;
    - ``vM`` -- chosen valuation of `M` (default ``None``, read from a model);
    - ``base_embedding`` -- exact constant inclusion (default ``None``,
      using Sage coercion), as in ``extend_component_valuation``;
    - ``fallback`` -- exact residual-factorization callable (default ``None``).

    OUTPUT:

    A tuple of ``ComponentResidueField`` objects, one for each component
    of the normalization of the reduced arithmetic special fibre over
    `k_M`. Their ``valuation_extension()`` objects are exactly those
    returned by ``extend_component_valuation``, retaining the restriction
    evidence and field-model
    status. Each component exposes its function field, reduction/lift,
    inverse coordinate maps, explicit `k_M` embedding, and original/lower
    residue inclusions. Ordering is not canonical. Neither semistability
    nor geometric irreducibility of the components is asserted.

    ASSUMPTIONS:

    The input is subject to the regularity and presentation assumptions of
    ``extend_component_valuation``. No semistability or geometric
    irreducibility of the arithmetic special-fibre components is required.

    ALGORITHM:

    Remove repeated source valuations by Sage equality, retaining the
    first supplied object. Apply the complete valuation-extension operation
    to each distinct source, then its residue-field construction. Verify
    that the outputs have one compositum parent and distinct valuations.
    Distinct source restrictions cannot give the same target valuation;
    within each fibre completeness and conservation of local degrees
    are checked by ``extend_component_valuation``. Construct the constant,
    original and lower
    residue embeddings once, retaining their coordinate choices.
    No equality test based on a few arbitrary function values, extra
    comparison tower, or full-constant-field computation is used.

    EXAMPLES: see the module example for a split component and duplicate
    input. The same operation can be applied to the native valuations of
    its output for a further exact constant extension; the induced
    residue maps must then be composed through the retained isomorphisms.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [MCLF2026]_, Propositions 2.19 and 3.2, give the valuation
    description of normalization and normalized base change. The native
    complete fibres and their restriction identifications are documented
    at :func:`~.valuation_extensions.extend_component_valuation`.
    Distinct restrictions give disjoint fibres; the returned residue
    fields describe their normalized reduced components. The final
    distinctness check alone does not prove completeness.
    """
    valuations = tuple(valuations)
    if not valuations:
        raise ValueError(
            'a nonempty collection of component valuations is required')
    F = valuations[0].domain()
    sources = []
    for v in valuations:
        if v.domain() is not F:
            raise ValueError(
                'component valuations must have the identical domain')
        if v not in sources:
            sources.append(v)

    components, native = [], []
    for v in sources:
        for w in extend_component_valuation(
                v, M, vM, base_embedding=base_embedding, fallback=fallback):
            E = w.domain()
            if (components
                    and E is not components[0].valuation_extension().domain()):
                raise NotImplementedError(
                    'different compositum parents require explicit '
                    'transport maps')
            if w.valuation() in native:
                raise ArithmeticError(
                    'native component extension fibres overlap')
            C = ComponentResidueField(w, fallback=fallback)
            C.constant_base_field_embedding()
            C.residue_embedding(F)
            C.residue_embedding(E if isinstance(E, RationalFunctionField)
                                else E.base_field())
            components.append(C)
            native.append(w.valuation())
    return tuple(components)


def closed_point_fibre(inclusion, source_valuation, *, uniformizer=None):
    r"""Return all closed points above a valuation under a finite curve map.

    INPUT:

    - ``inclusion`` -- exact embedding `D -> E` of native function fields
      over finite fields, defining a finite nonconstant map of curves;
    - ``source_valuation`` -- nontrivial discrete valuation on `D`, trivial
      on constants, or an exact callable obtained by coordinate transport;
    - ``uniformizer`` -- element of `D` of least positive source value
      (default ``None``, obtained from the valuation). Required for a callable.

    OUTPUT: a list of native valuations on `E`, one for each closed point
    in the fibre, scaled to restrict to the supplied source valuation.
    Ramification multiplicities are discarded. No ordering is specified.

    ASSUMPTIONS:

    The map is a field embedding and the callable, if used, is an actual
    valuation with the stated uniformizer. These are supplied hypotheses.
    Native divisor, place and extension computations must be supported;
    inseparable inclusions are allowed. The source centre must be unique
    and the resulting fibre nonempty, or ``ArithmeticError`` is raised.

    ALGORITHM:

    Identify the source place by :func:`place_of_valuation`. Among the zeros
    of the pulled-back uniformizer retain those whose restricted valuation
    has that centre, using :func:`valuation_has_center_at`. Construct their
    valuations and scale by the source value divided by the target value
    of the uniformizer.

    MATHEMATICAL JUSTIFICATION:

    A point in the fibre is a zero of the pulled-back uniformizer. Other
    zeros are excluded by the full source prime ideal, not by a sample of
    functions. Two valuations at the same source point differ by a positive
    scalar, which the uniformizer determines. The construction concerns
    points on normal curves and does not require separability of the map.
    This is the residue-point construction used in [BDWZ2026]_, Section 3.1.

    PROOF STATUS:

    The centre criterion and normalization are explained above and in
    :func:`valuation_has_center_at`; divisor and valuation extension
    computations are delegated to Sage. MCLF BOOK: A full proof is intended
    for a future revision.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import closed_point_fibre
        sage: D.<x> = FunctionField(GF(3))
        sage: E.<t> = FunctionField(GF(3))
        sage: w, = closed_point_fibre(D.hom(t^3), D.valuation(x))
        sage: w(t), w(t^3)
        (1/3, 1)
    """
    pi = (source_valuation.uniformizer() if uniformizer is None
          else uniformizer)
    P = place_of_valuation(source_valuation, uniformizer=pi)
    image = inclusion(pi)
    result = []
    for Q in image.zeros():
        if not valuation_has_center_at(
                lambda z: inclusion(z).valuation(Q), P):
            continue
        w = valuation_at_place(Q)
        result.append(w.scale(source_valuation(pi)/w(image)))
    if not result:
        raise ArithmeticError('a finite nonconstant curve map has nonempty fibres')
    return result


def place_of_valuation(valuation, *, uniformizer=None):
    r"""Identify the closed place of a function-field valuation.

    INPUT:

    - ``valuation`` -- nontrivial discrete valuation on a native function
      field over finite constants, trivial on constants; an exact transported
      callable is also allowed;
    - ``uniformizer`` -- element of its domain of least positive value
      (default ``None``, read from the valuation); required for a callable.

    OUTPUT: the unique native place with this valuation ring.

    ASSUMPTIONS: the valuation and uniformizer have the stated properties;
    these are not inferred from finitely many evaluations.

    ALGORITHM: take the zeros of the uniformizer and select its centre by
    :func:`valuation_has_center_at`. Reject a nonunique or missing centre.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The centre is a zero of any element of positive value. The full prime
    ideal distinguishes it from any other zeros; see
    :func:`valuation_has_center_at` for the criterion.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import place_of_valuation
        sage: D.<x> = FunctionField(GF(3))
        sage: place_of_valuation(D.valuation(1/x)).is_infinite_place()
        True
    """
    pi = valuation.uniformizer() if uniformizer is None else uniformizer
    places = [P for P in pi.zeros() if valuation_has_center_at(valuation, P)]
    if len(places) != 1:
        raise ArithmeticError('valuation does not identify one place')
    return places[0]


def valuation_has_center_at(valuation, place):
    r"""Test whether a valuation has centre at a specified closed place.

    INPUT:

    - ``valuation`` -- a nontrivial discrete valuation or exact callable
      on the place's function field, trivial on its finite constants;
    - ``place`` -- native place on that field.

    OUTPUT: a Boolean, independent of positive rescaling of the valuation.

    ASSUMPTIONS: the callable is an actual valuation on the specified field.
    Passing the following tests does not prove this hypothesis.

    ALGORITHM: use the sign of the rational coordinate to choose the finite
    or infinite maximal order, then test positivity on every generator of
    the place's prime ideal.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The sign puts the relevant rational order inside the valuation ring.
    Its integral closure is also inside, since valuation rings are
    integrally closed. Positivity on all prime-ideal generators therefore
    identifies the maximal ideal giving the centre. This argument assumes
    an actual valuation; a few values alone cannot establish one.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import (
        ....:     valuation_has_center_at, place_of_valuation)
        sage: D.<x> = FunctionField(GF(3))
        sage: v = D.valuation(x)
        sage: valuation_has_center_at(v.scale(2), place_of_valuation(v))
        True
    """
    D = place.function_field()
    x = D(D.rational_function_field().gen())
    if (valuation(x) < 0) != place.is_infinite_place():
        return False
    return all(valuation(g) > 0 for g in place.prime_ideal().gens())


def valuation_at_place(place):
    r"""Construct the native valuation belonging to a closed place.

    INPUT: ``place`` -- a native place on a function field `D` over a finite
    field, with supported native valuation-extension computations.

    OUTPUT: the valuation at ``place``, normalized by value one on the
    prime polynomial of the place below on `k(x)`, or on `1/x` at infinity.
    Its least positive value on `D` may be fractional.

    ASSUMPTIONS: native place and valuation presentations describe the same
    field. No separability assumption is imposed on the map to `k(x)`.

    ALGORITHM: extend the rational-place valuation to `D` and select the
    unique one with this centre. A missing or nonunique match is an error.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The complete extension fibre contains exactly one valuation ring at
    each place above the rational point. The centre test selects that ring,
    while restriction fixes the normalization. Completeness is delegated to
    Sage's native extension algorithm.

    EXAMPLES::

        sage: from wd_representations_of_curves.reduction import (
        ....:     valuation_at_place, place_of_valuation)
        sage: D.<x> = FunctionField(GF(3))
        sage: valuation_at_place(place_of_valuation(D.valuation(1/x)))(x)
        -1
    """
    D = place.function_field()
    B = D.rational_function_field()
    below = place
    while below.function_field() is not B:
        below = below.place_below()
    prime = (1/B.gen() if below.is_infinite_place()
             else B(below.prime_ideal().gen()))
    candidates = B.valuation(prime).extensions(D)
    matches = [w for w in candidates if valuation_has_center_at(w, place)]
    if len(matches) != 1:
        raise ArithmeticError('native valuations do not identify one target place')
    return matches[0]



# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class LiftedBranch:
    r"""An arithmetic closed point above a specified outgoing branch.

    Obtain these objects from :func:`lift_outgoing_branches`. The
    constructor retains the source pair or earlier lift, target component,
    native extended valuation and the source/target places used to
    identify the fibre. It does not certify arbitrary caller-built data.

    The valuation is normalized to restrict to the supplied source
    valuation; its value group need not be `\mathbb Z`. A place denotes
    one arithmetic closed point, not one of its geometric points.
    Its absolute degree over the specified arithmetic base is the length
    of its geometric Frobenius orbit, independently of ramification.

    INPUT:

    - ``source`` -- original pair `(v,\bar v)` or ``LiftedBranch``;
    - ``component`` -- target ``ComponentResidueField``;
    - ``valuation`` -- native point valuation on the target residue field;
    - ``source_place`` -- source closed place in the compatible residue model;
    - ``place`` -- target closed place above it.

    OUTPUT: a record of one arithmetic closed point, with its residue
    embedding and Frobenius orbit degree. Obtain it from
    ``lift_outgoing_branches``; arbitrary constructor data are not verified.

    EXAMPLES: see the module example. The residue maps remain those of
    :class:`~wd_representations_of_curves.residue_fields.ComponentResidueField`,
    so existing reduction/lift data and candidate/full provenance remain
    accessible through :meth:`component`.
    """

    def __init__(self, source, component, valuation, source_place, place):
        self._source, self._component = source, component
        self._valuation = valuation
        self._source_place, self._place = source_place, place

    def source_branch(self):
        r"""Return the input pair `(v,\bar v)` or previous ``LiftedBranch``."""
        return self._source

    def component(self):
        """Return the identical target arithmetic component."""
        return self._component

    def valuation(self):
        """Return the native valuation on the target residue function field."""
        return self._valuation

    def residue_field(self):
        r"""Return the exact finite residue field `\kappa(Q)` of this point."""
        return self._component._repair.run(self._valuation.residue_field)

    def constant_base_field_embedding(self):
        r"""Return the specified inclusion `k_M\longrightarrow\kappa(Q)`.

        OUTPUT: the exact finite-field morphism obtained by reducing the
        component's retained arithmetic constant inclusion at this point.
        The codomain is :meth:`residue_field`, possibly a finite quotient
        presentation. No embedding is chosen from cardinalities alone.

        ASSUMPTIONS: this branch was constructed from a compatible
        component and point valuation by :func:`lift_outgoing_branches`.

        ALGORITHM: reduce the actual image of the generator of `k_M`
        and construct its ring homomorphism, retaining the raw residue
        parent. Sage 10.8's specialized prime-field homomorphism rejects
        finite quotient codomains; the generic ring constructor handles
        these without changing coordinates.

        MATHEMATICAL JUSTIFICATION: nonzero finite constants have value
        zero, so reduction restricts to an injective field homomorphism.

        EXAMPLES::

            sage: from wd_representations_of_curves.covers import cover_components
            sage: from wd_representations_of_curves.reduction import lift_outgoing_branches
            sage: X.<x> = FunctionField(QQ)
            sage: R.<y> = X[]
            sage: F = X.extension(y^2+y-x, 'y')
            sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(2)))
            sage: C, = cover_components(F.coerce_map_from(X), [v])
            sage: D = v.residue_field(); t = D.gen()
            sage: b, = lift_outgoing_branches([(v, D.valuation(t^2+t+1))], [C])
            sage: rho = b.constant_base_field_embedding()
            sage: rho.codomain() is b.residue_field(), b.absolute_degree()
            (True, 4)
        """
        def inclusion():
            i = self._component.constant_base_field_embedding()
            k = i.domain()
            return RingHomomorphism_im_gens(
                Hom(k, self.residue_field()),
                [self._valuation.reduce(i(k.gen()))])
        return self._component._repair.run(inclusion)

    def absolute_degree(self):
        r"""Return `[\kappa(Q):k_M]`, the geometric Frobenius orbit length.

        INPUT: none.

        OUTPUT: a positive exact integer, measured over the specified
        arithmetic base `k_M`, not over the presentation's constants or
        the full component constants. Ramification has no effect on this
        degree and does not create additional points.

        ALGORITHM: construct the retained finite residue inclusion and
        compare its field cardinalities. This includes any nontrivial
        component constant degree exactly once.

        EXAMPLES::

            sage: from wd_representations_of_curves.reduction import (
            ....:     base_change_components, lift_outgoing_branches)
            sage: X.<x> = FunctionField(QQ)
            sage: g = GaussValuation(X._ring, QQ.valuation(2))
            sage: v = X.valuation(g.augmentation(X._ring.gen(), 1/2))
            sage: R.<a> = QQ[]
            sage: M = NumberField(a^2-2, 'a')
            sage: D = v.residue_field()
            sage: branch = (v, D.valuation(D.gen()^2+D.gen()+1))
            sage: cs = base_change_components([v], M, M.valuation(2))
            sage: b, = lift_outgoing_branches([branch], cs)
            sage: b.absolute_degree(), b.valuation().value_group().gen()
            (2, 1/2)
            sage: [b.frobenius_fixed_count(a) for a in [1, 2, 3, 4]]
            [0, 2, 0, 2]
        """
        i = self.constant_base_field_embedding()
        q, size = i.domain().cardinality(), i.codomain().cardinality()
        d = ZZ(size.log(q))
        if d <= 0 or q**d != size:
            raise ArithmeticError('residue cardinalities do not give a field degree')
        return d

    def frobenius_fixed_count(self, a=1):
        r"""Count geometric points of this branch fixed by Frobenius to `a`.

        INPUT: a positive exact integer ``a`` (default one), over `k_M`.

        OUTPUT: `d` if `d\mid a`, otherwise zero, where
        `d=[\kappa(Q):k_M]`. Both Frobenius conventions have this count.

        ALGORITHM: the geometric points of one arithmetic closed point
        form a single orbit of length `d`. See :meth:`absolute_degree`.
        """
        a = _positive_degree(a)
        d = self.absolute_degree()
        return d if a % d == 0 else ZZ.zero()

    def residue_embedding(self):
        """Return the retained inclusion of normalized residue function fields."""
        v, _ = _branch_valuations(self._source)
        return self._component.residue_embedding(v.domain())

    def source_isomorphisms(self):
        """Return the original raw-to-native source residue maps and their inverse."""
        v, _ = _branch_valuations(self._source)
        return self._component.isomorphisms(v.domain())

    def source_place(self):
        """Return the source closed point in its native residue coordinates."""
        return self._source_place

    def place(self):
        """Return the target closed point as a native Sage place."""
        return self._place

    def __repr__(self):
        """Describe the retained closed point without computing its degree."""
        return f"Lifted outgoing branch at {self._place}"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _branch_valuations(branch):
    """Read a supplied pair or the target valuations of an earlier lift."""
    if isinstance(branch, LiftedBranch):
        return (branch.component().valuation_extension().valuation(),
                branch.valuation())
    return branch


def _lift_branch(branch, C):
    """Compute one branch fibre, within the component's arithmetic scope."""
    v, bar_v = _branch_valuations(branch)
    inclusion = C.residue_embedding(v.domain())
    D = inclusion.domain()
    to_D, from_D = C.isomorphisms(v.domain())
    if isinstance(branch, LiftedBranch):
        to_previous, from_previous = branch.component().isomorphisms()
        pi = to_D(from_previous(bar_v.uniformizer()))
        to_source = lambda z: to_previous(from_D(z))
    elif bar_v.domain() is v.residue_field():
        pi = to_D(bar_v.uniformizer())
        to_source = from_D
    elif bar_v.domain() is D:
        pi = bar_v.uniformizer()
        to_source = D
    else:
        raise ValueError('branch valuation must use the raw residue field '
                         'or the retained native source model')
    value = lambda z: bar_v(to_source(z))
    P = place_of_valuation(value, uniformizer=pi)
    E = inclusion.codomain()
    coercion = E.coerce_map_from(D)
    # Equality on all field generators verifies equality of embeddings,
    # not equality of valuations from a finite sample of function values.
    if (bar_v.domain() is D and coercion is not None
            and all(to_source(z) == z and coercion(z) == inclusion(z)
                    for z in _generators(D))):
        try:
            extensions = bar_v.extensions(E)
        except NotImplementedError:
            pass  # In particular, changed constant bases and mapped infinity.
        else:
            if not extensions:
                raise ArithmeticError('native extension returned an empty fibre')
            return [LiftedBranch(branch, C, w, P,
                                 place_of_valuation(w))
                    for w in extensions]
    return [LiftedBranch(branch, C, w, P, place_of_valuation(w))
            for w in closed_point_fibre(inclusion, value, uniformizer=pi)]
