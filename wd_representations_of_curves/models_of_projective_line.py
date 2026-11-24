r"""Models of the projective line
=================================

Mathematical background
-----------------------

Let `X=\mathbb P^1_K`, where `K` is a local field of characteristic zero;
write `F_X=K(x)` for its function field. A normal model `\mathcal X`
of `X` is determined by a
finite nonempty set `V(\mathcal X)` of type-II valuations on `F_X`,
see [MCLF2026]_, Theorem 2.1.

A model `\mathcal{X}` is *potentially semistable* if its normalized base
change `\mathcal X_L` to some finite extension `L/K` is semistable; such an
extension *resolves* the model. It *separates* a marking `S\subset X`
if, after a sufficiently large resolving extension, the closure of
`S_L` is finite etale over `\mathcal O_L` and lies in the smooth locus
of `\mathcal X_L/\mathcal O_L`. Given a marking `S\subset X` of degree at
least three, there exists a (unique) minimal potentially semistable model
`\mathcal{X}` of `X` which separates `S`; we say that `\mathcal{X}`
*stabilizes* `S`.

Let `\mathcal{X}` be a potentially semistable model of `X`. Choose a
sufficiently large resolving Galois extension `L/K` such that all components
of the special fiber `\mathcal{X}_{L,s}` are absolutely irreducible and all
nodes are rational over the residue field `\mathbb{F}_L` of `L`. The
*dual graph* of `\mathcal{X}_L` is the graph `\Delta=(V,E)` where
`V=V(\mathcal{X}_L)` and `E` is the set of nodes of
`\mathcal{X}_{L,s}`. It is independent of the chosen extension `L/K` and
carries a natural action of `{\rm Gal}(L/K)`. As `X` has genus zero,
`\Delta` is a tree.

The model `\mathcal{X}` is called *centered* if `\Delta` has a vertex fixed
by the action of `\operatorname{Gal}(L/K)`, equivalently if it
admits a Galois invariant orientation ([SerreTrees]_, Chapter I, §2.2,
Corollary to Proposition 10). Given a Galois invariant vertex `v_0`, we call
`(\mathcal X,v_0)` a *rooted potentially semistable model* with *root* `v_0`.
The choice of `v_0` then determines a Galois invariant orientation where the
edges are oriented away from the root. The branch of a node in the direction
of the root is called an *outgoing branch*.

For more details, see [BDWZ2026]_, Section 4.1.

Implementation
--------------

Throughout the implementation, the local field is represented by an exact
number field `K` (including `\mathbb Q`) with a unique place above the
chosen residue characteristic `p`. Its valuation `v_K` is normalized by
`v_K(p)=1`, and its completion is the local field considered above.
Function fields and polynomials are defined over this exact field `K`.
All computations in this module take place over `K`, using its valuation
and residue field; no completion, splitting field or other extension of
the ground field is constructed. These conventions apply throughout.

In polynomial computations, an inductive valuation on `K[y]` satisfies
`v(y)\geq0` by definition and is finite on nonzero polynomials. A final
augmentation of value `+\infty` gives an inductive *pseudovaluation*, in
Sage's terminology. Such pseudovaluations occur as endpoints of the tree.

The main function :func:`model_from_marking` takes a squarefree polynomial
`f\in K[x]` of degree at least two and returns a rooted potentially
semistable model `(\mathcal{X},v_0)`, where `\mathcal{X}` is the model
stabilized by the marking `S=\{f=0\}\cup\{\infty\}` and the root `v_0` is
the least element of `V(\mathcal{X})` with respect to the partial order on
`X^{\rm an}` which has `\infty` as its least element. The returned object is
an instance of the class :class:`ModelOfProjectiveLine`.


The class :class:`ModelOfProjectiveLine` represents a normal model
`\mathcal X` by its finite set of component valuations `V(\mathcal X)`
on `F_X` and a selected component valuation `v_0` as root. A model
can also be constructed directly from these valuations. The methods
:meth:`~ModelOfProjectiveLine.valuations`,
:meth:`~ModelOfProjectiveLine.root_valuation` and
:meth:`~ModelOfProjectiveLine.function_field` give access to these data.

The method :meth:`~ModelOfProjectiveLine.check` assesses potential
semistability and whether the root is Galois invariant; it also reports
missing component valuations. The method
:meth:`~ModelOfProjectiveLine.permanent_completion` returns a new model
with the additional component valuations required for potential
semistability.

For a centered potentially semistable model,
:meth:`~ModelOfProjectiveLine.outgoing_branches` computes the outgoing
branches `B^+_{X,K}` for the orientation away from the root. Each branch
is returned as a pair `(v,\bar v)`, where `v` is a component valuation
on `F_X` and `\bar v` is the valuation of a closed point on the
normalization of that component, with function field `\kappa(v)`.

EXAMPLES:

We construct the potentially semistable model from Section 5.1, defined by
the polynomial `f=x^6 + 15x^4 + 75x^2 + 62625` over `K=\mathbb{Q}_5`::

    sage: from wd_representations_of_curves.models_of_projective_line import (
    ....:     ModelOfProjectiveLine, model_from_marking)
    sage: F.<x> = FunctionField(QQ)
    sage: vK = QQ.valuation(5)
    sage: f = x^6 + 15*x^4 + 75*x^2 + 62625
    sage: model = model_from_marking(F, vK, f)
    sage: model
    Model of the projective line with 2 component valuations
    sage: model.function_field()
    Rational function field in x over Rational Field
    sage: for v in model.valuations():
    ....:     print(v)
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2 ]
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2, v(x^2 + 105) = 2 ]
    sage: model.root_valuation()
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2 ]
    sage: print(model.check())
    {'potentially_semistable': True, 'root_geometrically_unique': True, 'centered': True, 'missing_valuations': ()}

An outgoing branch is represented by a pair `(v,\bar{v})`, where `v` is the
valuation corresponding to the vertex it is based on, and `\bar{v}` is a discrete
valuation on the residue field of `v`. The constructed model has a unique outgoing
branch, connecting the two vertices `v_1,v_2`::

    sage: len(model.outgoing_branches())
    1
    sage: v, point = model.outgoing_branches()[0]
    sage: v
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2 ]
    sage: point
    (x + 1)-adic valuation
    sage: v.reduce((x^2+5)/5)
    x + 1

A model can also be supplied through its component valuations. For
example, we define the model corresponding to `v_0` and `v_2`, where `v_0`
is the Gauss valuation. This model is not potentially semistable. Permanent
completion returns a new model containing the missing component `v_1`::

    sage: vg = F.valuation(GaussValuation(F._ring, vK))
    sage: vg
    5-adic valuation
    sage: v1, v2 = model.valuations()
    sage: incomplete = ModelOfProjectiveLine([vg, v2])
    sage: incomplete.check()['missing_valuations']
    (Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2 ],)
    sage: completed = incomplete.permanent_completion()
    sage: completed
    Model of the projective line with 3 component valuations
    sage: for v in completed.valuations():
    ....:     print(v)
    5-adic valuation
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2, v(x^2 + 105) = 2 ]
    Valuation on rational function field induced by [ Gauss valuation induced by 5-adic valuation, v(x) = 1/2 ]
    sage: completed.root_valuation()
    5-adic valuation

"""

from dataclasses import dataclass, field, replace
from operator import index as integer_index

from sage.all import GaussValuation, PolynomialRing, QQ, ZZ, infinity, parent
from sage.categories.number_fields import NumberFields
from sage.geometry.newton_polygon import NewtonPolygon
from sage.rings.valuation.inductive_valuation import (
    FiniteInductiveValuation, InfiniteInductiveValuation,
)
from sage.rings.valuation.limit_valuation import LimitValuation
from sage.rings.function_field.function_field_rational import RationalFunctionField
from sage.rings.function_field.valuation import FunctionFieldMappedValuation_base
from sage.structure.sage_object import SageObject

from .local_fields import _check_constant_valuation


# -----------------------------------------------------------------------------
# Models from markings
# -----------------------------------------------------------------------------


def model_from_marking(F, v_K, f, *, return_tree=False):
    r"""Return a model of the projective line stabilized by the given marking.

    INPUT:

    - ``F`` -- a rational function field `K(x)` over a number field `K`
    - ``v_K`` -- a `p`-adic valuation on `K`
    - ``f`` -- an element of `F` which is a polynomial in `x`
    - ``return_tree`` -- a boolean (default ``False``)

    The input `f` must be a squarefree polynomial in `x`
    of degree at least two. It may be given as an element of the polynomial 
    subring or as an element of `F` with constant denominator.


    OUTPUT:

    An instance of :class:`ModelOfProjectiveLine` representing the rooted
    model `(\mathcal{X},v_0)` stabilized by the marking
    `S=\{f=0\}\cup\{\infty\}`.

    Here `F` is interpreted as the function field of the projective line `X`. 
    The model `\mathcal{X}` is the unique model stabilized by `S`, and its root
    `v_0` is the least element of `V(\mathcal{X})` in the order on
    `X^{\rm an}` with `\infty` as its least element. See [BDWZ2026]_,
    Section 4.1 and Proposition 4.2.

    With ``return_tree=True``, the result is ``(model, tree)`` where ``tree``
    is the completed construction tree before contraction and endpoint
    deletion, an instance of :class:`ValuationTree`.


    ALGORITHM:

    After a coordinate change of the form `x\leftarrow \pi^n x`,
    we may assume that `f\in K[x]` is monic and integral. The valuations
    defining the desired model can then be represented as finite inductive
    valuations on the polynomial ring `K[x]`.

    The core of the algorithm consists in constructing a permanently closed
    valuation tree `T` on `K[x]`, rooted at the Gauss valuation, whose leaves
    approximate or equal the type-I valuations defined by `f`. This is a
    variant of the MacLane algorithm.


    1. Compute incomparable Mac Lane approximants for the local factors
       of `f`. Use the corresponding limit valuations to refine them until
       ``geometric_root_count(v, f) == 1``, or an infinite inductive
       pseudovaluation is reached.

    2. Insert these endpoints into a tree rooted at the Gauss valuation,
       adjoining missing infima. Limit valuations themselves are not stored
       in the tree.

    3. Permanently complete the paths to the leaves using
       :meth:`ValuationTree.permanent_completion`.

    4. Before deleting the endpoints, contract the initial chain while
       the root has a single child `w` which is finite, is not an endpoint,
       has no component jumps below it, and satisfies
       ``geometric_root_count(w, f) == f.degree()``. Discard the contracted
       vertices and the endpoints, retaining every other finite vertex.
       Construct the model from these component valuations and the
       parameter `y` supplied by :func:`integral_model_of_polynomial`.

    A finite endpoint replaces a type-I point by discs each containing
    exactly one root of `f`. Shrinking these discs towards their roots
    produces no further branching, so this replacement preserves the
    component jumps and infima needed for the model. Since `f` is
    squarefree, sufficiently small discs separate its geometric roots.

    TODO: Prove that deleting endpoints and contracting the initial
    chain preserve separation and permanent completeness. Show moreover
    that every retained geometric component has at least three special
    points (nodes or markings), so the model *stabilizes* the marking.

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     model_from_marking)
        sage: F.<x> = FunctionField(QQ)
        sage: model, tree = model_from_marking(
        ....:     F, QQ.valuation(5), x^2+1, return_tree=True)
        sage: model
        Model of the projective line with 1 component valuation
        sage: tree
        Rooted valuation tree with 3 vertices
        sage: model.check()['centered']
        True
        sage: model.function_field() is F
        True
        sage: wild = model_from_marking(F, QQ.valuation(2), x^2+2)
        sage: wild.root_valuation()(x^2+2)
        3

    Over the nontrivial number field K=QQ(sqrt(5)), the prime above 5
    is unique, and the roots below have distinct reductions::

        sage: R.<t> = QQ[]
        sage: K.<a> = NumberField(t^2 - 5)
        sage: v_K = QQ.valuation(5).extension(K)
        sage: F.<x> = FunctionField(K)
        sage: model = model_from_marking(F, v_K, (x-1)*(x-2))
        sage: len(model.valuations()), model.root_valuation()(x)
        (1, 0)
        sage: model.check()['centered']
        True
    """
    g, y = integral_model_of_polynomial(F, v_K, f)
    if g.degree() < 2:
        raise ValueError('the finite marking must have degree at least two')
    if not g.is_squarefree():
        raise ValueError('the marking must be squarefree')
    tree = ValuationTree(GaussValuation(g.parent(), v_K))
    endpoints = set()
    for v in v_K.mac_lane_approximants(g, require_incomparability=True):
        w = LimitValuation(v, g)
        while v.is_discrete_valuation():
            n = geometric_root_count(v, g)
            if n == 1:
                break
            if n == 0:
                raise AssertionError('bug in model_from_marking: an '
                                     'approximating discoid contains no '
                                     'root of the marking')
            w._improve_approximation()
            v = w._approximation
        endpoints.add(tree.insert_valuation(v))
    tree.permanent_completion()

    # Contract the initial chain before deleting the endpoints.
    root = tree.root
    discarded = set()
    while len(tree.vertices[root].children) == 1:
        child = tree.vertices[root].children[0]
        w = tree.vertices[child].valuation
        if child in endpoints or not w.is_discrete_valuation():
            break
        if component_jumps(w):
            break
        if geometric_root_count(w, g) != g.degree():
            break
        discarded.add(root)
        root = child
    retained = [i for i, v in enumerate(tree.vertices)
                if i not in discarded and i not in endpoints
                and v.valuation.is_discrete_valuation()]
    if root not in retained:
        raise AssertionError('bug in model_from_marking: endpoint deletion '
                             'removed the selected root')
    retained = (root,)+tuple(i for i in retained if i != root)
    model = ModelOfProjectiveLine.from_tree(
        F, tree, component_vertices=retained, y=y)
    if not model.check()['centered']:
        raise AssertionError('bug in model_from_marking: the constructed '
                             'model failed the centeredness criterion')
    return (model, tree) if return_tree else model


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------


class ModelOfProjectiveLine(SageObject):
    r"""A normal model of the projective line.

    Let `X=\mathbb{P}_K^1` be the projective line with function field
    `F_X=K(x)`. A normal model `\mathcal{X}` of `X` is represented by
    a finite nonempty set `V(\mathcal{X})` of type-II valuations on `F_X`.

    INPUT:

    - ``valuations`` -- a nonempty iterable of valuations

    These valuations must all be valuations of type II on the identical
    rational function field `F=K(x)`, where `K` is a number field, and
    restrict to the same `p`-adic valuation `v_K`.

    It is furthermore assumed that all valuations are supplied by finite
    inductive valuations in one common coordinate `y=\pi^n x`, above the
    Gauss valuation induced by `v_K`. Here `n\in\mathbb{Z}` and `\pi` is a
    uniformizer for `v_K`. In the resulting polynomial valuation order,
    the set ``valuations`` is assumed to have a least element `v_0`.

    OUTPUT:

    The object representing the model corresponding to ``valuations``.
    The least valuation is chosen as the root.

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     ModelOfProjectiveLine, polynomial_valuation)
        sage: R.<x> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(5))
        sage: F = FunctionField(QQ, 'x')
        sage: model = ModelOfProjectiveLine([
        ....:     F.valuation(vg.augmentation(x, 1)), F.valuation(vg)])
        sage: model
        Model of the projective line with 2 component valuations
        sage: model.root_valuation() is F.valuation(vg)
        True
        sage: model.check()['centered']
        True

    We now construct the inductive valuations `[v_G;y=1/2]` and
    `[v_G;y=1/2,y^2+5=2]` in the scaled coordinate `y=5x`, and transport
    them to `F`. The generator of `R` serves as the auxiliary coordinate
    `y` in the polynomial computations::

        sage: x = F.gen(); y = R.gen()
        sage: w1 = vg.augmentation(y, 1/2)
        sage: w2 = w1.augmentation(y^2+5, 2)
        sage: forward, backward = F.hom([x/5]), F.hom([5*x])
        sage: v1 = F.valuation((F.valuation(w1), forward, backward))
        sage: v2 = F.valuation((F.valuation(w2), forward, backward))
        sage: model = ModelOfProjectiveLine([v2, v1])
        sage: model
        Model of the projective line with 2 component valuations
        sage: model.root_valuation() is v1
        True
        sage: [v(x) for v in model.valuations()]
        [-1/2, -1/2]
        sage: [v((5*x)^2+5) for v in model.valuations()]
        [2, 1]
        sage: component, point = model.outgoing_branches()[0]
        sage: component is v1
        True
        sage: z = component.residue_field().gen()
        sage: point(z+1)
        1

    Mixing the Gauss presentation in `x` with the presentation of ``v1``
    in `y=5x` is rejected::

        sage: vg_x = F.valuation(vg)
        sage: ModelOfProjectiveLine([vg_x, v1])
        Traceback (most recent call last):
        ...
        ValueError: component valuations must be presented in a common polynomial coordinate

    We can express ``vg_x`` in the coordinate `y=5x` explicitly, using
    :func:`polynomial_valuation`, before constructing the model::

        sage: w = polynomial_valuation(vg_x, n=1)
        sage: vg_scaled = F.valuation((F.valuation(w), forward, backward))
        sage: model = ModelOfProjectiveLine([vg_scaled, v1])
        sage: model
        Model of the projective line with 2 component valuations
        sage: model.root_valuation() is v1
        True
        sage: [v(x) for v in model.valuations()]
        [0, -1/2]
    """

    def __init__(self, valuations):
        values = tuple(valuations)
        if not values:
            raise ValueError('a nonempty set of component valuations is required')
        F = values[0].domain()
        _check_function_field(F)
        if any(v.domain() is not F for v in values):
            raise ValueError('component valuations must have the same domain')
        presentations = [_inductive_presentation(v) for v in values]
        scaling = presentations[0][1]
        if any(n != scaling for _, n in presentations):
            raise ValueError('component valuations must be presented in '
                             'a common polynomial coordinate')
        polynomials = [w for w, _ in presentations]
        vK = polynomials[0].restriction(F.constant_field())
        if any(w.restriction(F.constant_field()) != vK for w in polynomials):
            raise ValueError('component valuations must have one '
                             'constant restriction')
        distinct = []
        for v, w in zip(values, polynomials):
            if not any(_equal(w, u) for _, u in distinct):
                distinct.append((v, w))
        roots = [w for _, w in distinct
                 if all(w <= u for _, u in distinct)]
        if not roots:
            raise ValueError('the component valuations must have a least '
                             'element as root')
        root = roots[0]
        tree = ValuationTree(root)
        indices = tuple(tree.insert_valuation(w) for _, w in distinct)
        c = vK.uniformizer()**scaling
        self._initialize(F, tree, indices, c*F.gen(),
                         tuple(v for v, _ in distinct))

    @classmethod
    def from_tree(cls, F, tree, *, component_vertices=None, y=None):
        r"""Return a model constructed from a valuation tree.

        INPUT:

        - ``F`` -- a rational function field
        - ``tree`` -- a :class:`ValuationTree`
        - ``component_vertices`` -- an iterable of vertex indices or
          ``None`` (default)
        - ``y`` -- an element of `F`, or ``None`` (default, meaning ``F.gen()``)

        The tree valuations must have domain ``F._ring``, whose generator
        is interpreted as `y\in F=K(x)`. It is assumed that
        
        .. MATH::
        
            y=\pi^n x,
            
        where `n\in\mathbb{Z}` and `\pi` is a uniformizer for `v_K`. 
        
        The incidence structure on the tree must be induced by the partial 
        ordering on the valuations provided by the restriction to `K[y]`. 
        The tree must also be closed under infima with respect to this 
        ordering.

        The selected valuations must be finite and form a nonempty set
        with a least element.
        

        OUTPUT:

        An instance of :class:`ModelOfProjectiveLine` whose components are
        the valuations induced by the elements of ``component_vertices``.
        If ``component_vertices`` is not given then all
        vertices of the tree are chosen. 


        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine, ValuationTree)
            sage: F = FunctionField(QQ, 'x'); R = F._ring; x = R.gen()
            sage: vg = GaussValuation(R, QQ.valuation(5))
            sage: tree = ValuationTree(vg)
            sage: i = tree.insert_valuation(vg.augmentation(x, 1))
            sage: model = ModelOfProjectiveLine.from_tree(F, tree)
            sage: model.component_vertices()
            (0, 1)
            sage: model.tree()
            Rooted valuation tree with 2 vertices
            sage: model.outgoing_branches()[0][0] is model.root_valuation()
            True

        The same tree can be interpreted in the parameter `y=5x`::

            sage: model = ModelOfProjectiveLine.from_tree(F, tree, y=5*F.gen())
            sage: model.parameter()
            5*x
            sage: [v(F.gen()) for v in model.valuations()]
            [-1, 0]
            sage: v, bar_v = model.outgoing_branches()[0]
            sage: bar_v(v.reduce(model.parameter()))
            1
        """
        _check_function_field(F)
        if not isinstance(tree, ValuationTree):
            raise TypeError('tree must be a ValuationTree')
        if tree.polynomial_ring is not F._ring:
            raise ValueError('the tree polynomial ring must be F._ring')
        indices = _vertex_indices(tree, component_vertices)
        retained, mapping = tree.subtree(indices)
        if any(not isinstance(v.valuation, FiniteInductiveValuation)
               for v in retained.vertices):
            raise TypeError('component valuations must be finite inductive '
                            'polynomial valuations')
        indices = tuple(mapping[i] for i in indices)
        if retained.root not in indices:
            raise ValueError('the component valuations must have a least '
                             'element as root')
        if y is None:
            y = F.gen()
        if parent(y) is not F:
            raise ValueError('y must belong to F')
        K = F.constant_field()
        try:
            c = K(y/F.gen())
        except (TypeError, ValueError):
            raise ValueError('y must have the form pi^n*x') from None
        v_K = retained.gauss.restriction(K)
        pi = v_K.uniformizer()
        n = v_K(c)/v_K(pi) if c else infinity
        if n not in ZZ or c != pi**n:
            raise ValueError('y must have the form pi^n*x')
        model = cls.__new__(cls)
        model._initialize(F, retained, indices, y)
        return model

    def valuations(self):
        r"""Return the distinct component valuations.

        Their domain is the identical parent given by :meth:`function_field`.
        The list constructor retains the input objects and their residue
        maps; :meth:`from_tree` constructs these field valuations once.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: ModelOfProjectiveLine([v]).valuations() == (v,)
            True
        """
        return self._valuations

    def root_valuation(self):
        r"""Return the selected least component valuation.

        Its domain is :meth:`function_field`. Leastness refers to the
        internal polynomial order. Geometric uniqueness remains
        a separate condition assessed by :meth:`check`.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: ModelOfProjectiveLine([v]).root_valuation() is v
            True
        """
        return self._root

    def function_field(self):
        r"""Return `K(x)`, the common domain of branch components.

        Retain the supplied parent, even when computations use a different
        internal coordinate.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: ModelOfProjectiveLine([v]).function_field() is F
            True
        """
        return self._function_field

    def tree(self):
        r"""Return an independent copy of the retained polynomial tree.

        Vertex indices agree with :meth:`component_vertices`. Other
        vertices are auxiliary infima, not components of this model.
        Modifying the returned tree does not change the model.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: len(ModelOfProjectiveLine([v]).tree().vertices)
            1
        """
        return self._tree.copy()

    def component_vertices(self):
        r"""Return indices in :meth:`tree`, in the order of :meth:`valuations`.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: ModelOfProjectiveLine([v]).component_vertices()
            (0,)
        """
        return self._component_vertices

    def parameter(self):
        r"""Return the parameter `y\in F` of the polynomial valuation tree.

        A polynomial `f` in the tree coordinate represents `f(y)` in `F`.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: vg = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
            sage: ModelOfProjectiveLine([vg]).parameter()
            x
        """
        return self._y

    def permanent_completion(self):
        r"""Return a refined model which is potentially semistable.

        OUTPUT:

        An instance of :class:`ModelOfProjectiveLine` representing a refinement
        of the present model which is potentially semistable.

        The original model is unchanged.

        ALGORITHM: 
        
        On a copy of the tree, insert the component jumps of all paths
        from the Gauss valuation to the leaves, including jumps below
        the current root.


        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: R.<x> = QQ[]
            sage: vg = GaussValuation(R, QQ.valuation(5))
            sage: a = vg.augmentation(x, 1)
            sage: b = a.augmentation(x-5, 2)
            sage: c = a.augmentation(x+5, 2)
            sage: F = FunctionField(QQ, 'x')
            sage: model = ModelOfProjectiveLine([F.valuation(v) for v in (vg,b,c)])
            sage: completed = model.permanent_completion()
            sage: isinstance(completed, ModelOfProjectiveLine)
            True
            sage: completed is model
            False
            sage: len(completed.valuations()), len(model.valuations())
            (4, 3)
        """
        tree = self._tree.copy()
        tree.permanent_completion()
        values = list(self._valuations)
        indices = list(self._component_vertices)
        components = set(indices)
        for i, vertex in enumerate(tree.vertices):
            if i not in components:
                indices.append(i)
                values.append(self._field_valuation(vertex.valuation))
        model = type(self).__new__(type(self))
        model._initialize(self._function_field, tree, tuple(indices),
                          self._y, tuple(values))
        return model

    def check(self):
        r"""Return a report on the properties of the model.

        OUTPUT:

        A dictionary with the following keys:

        - ``'root_geometrically_unique'`` -- boolean: whether the root
          valuation extends uniquely under every finite extension of `K`.
        - ``'potentially_semistable'`` -- boolean: whether the model is
          potentially semistable; ``None`` if the root is not geometrically
          unique, in which case potential semistability is not assessed.
        - ``'centered'`` -- boolean: ``True`` exactly when the root is
          geometrically unique and the model is potentially semistable.
        - ``'missing_valuations'`` -- tuple of valuations on `F` added by
          :meth:`permanent_completion`, also computed when the root is not
          geometrically unique.

        ALGORITHM: Compare the component set with its permanent completion
        and test that there are no component jumps below the selected root.

        TODO: Prove that the absence of jumps below the root detects geometric
        uniqueness and that permanent completion characterizes potential
        semistability.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: R.<x> = QQ[]
            sage: vg = GaussValuation(R, QQ.valuation(5))
            sage: F = FunctionField(QQ, 'x')
            sage: model = ModelOfProjectiveLine([F.valuation(vg.augmentation(x^2+2, 1))])
            sage: report = model.check()
            sage: report['root_geometrically_unique'], report['centered']
            (False, False)
            sage: report['potentially_semistable'] is None
            True
            sage: report['missing_valuations'] == (F.valuation(vg),)
            True
        """
        root = self._tree.vertices[self._tree.root].valuation
        unique = not component_jumps(root)
        completion = self.permanent_completion()
        missing = tuple(v for i, v in zip(completion.component_vertices(),
                                          completion.valuations())
                        if i not in self._component_vertices)
        return dict(potentially_semistable=(not missing) if unique else None,
                    root_geometrically_unique=unique,
                    centered=not missing and unique,
                    missing_valuations=missing)

    def outgoing_branches(self):
        r"""Return `B^+_{X,K}` for the orientation away from the root.

        The model is assumed to be centered and potentially semistable.

        OUTPUT:

        A tuple of pairs `(v, \bar{v})` representing the distinct outgoing
        branches of the rooted model.

        Here `v` is a component valuation on the function field underlying 
        the model and `\bar{v}` is a discrete valuation on the residue field
        of `v`. 


        ALGORITHM: For each non-root component, reduce a normalized key
        polynomial distinguishing it from its parent. Its unique irreducible
        factor determines the outgoing closed point.

        TODO: Justify independence of the chosen key polynomial and its
        presentation, including reductions that are powers.

        EXAMPLES:

        A model with one component has no outgoing branches::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ModelOfProjectiveLine)
            sage: F.<x> = FunctionField(QQ)
            sage: vg = GaussValuation(F._ring, QQ.valuation(5))
            sage: v_0 = F.valuation(vg)
            sage: ModelOfProjectiveLine([v_0]).outgoing_branches()
            ()

        Adding the component with `v_1(x)=1` gives one branch at `x=0`::

            sage: v_1 = F.valuation(vg.augmentation(F._ring.gen(), 1))
            sage: model = ModelOfProjectiveLine([v_0, v_1])
            sage: ((v, bar_v),) = model.outgoing_branches()
            sage: v is v_0
            True
            sage: bar_v
            (x)-adic valuation
        """
        report = self.check()
        if not report['root_geometrically_unique']:
            raise ValueError('the selected root has more than one geometric '
                             'extension; centeredness fails, and potential '
                             'semistability is not assessed')
        if not report['potentially_semistable'] or not report['centered']:
            raise ValueError('the model is not potentially semistable; '
                             'inspect missing_valuations or permanent_completion()')
        F = self._function_field
        tree = self._tree
        vK = tree.gauss.restriction(F.constant_field())
        pi = vK.uniformizer()
        s = vK(pi)
        branches = []
        components = dict(zip(self._component_vertices, self._valuations))
        for index in self._component_vertices:
            if index == tree.root:
                continue
            vertex = tree.vertices[index]
            w = vertex.valuation
            parent = tree.vertices[vertex.parent].valuation
            f = next(u.phi() for u in reversed(w.augmentation_chain())
                     if not u <= parent)
            value = parent(f)/s
            v = components[vertex.parent]
            original_f = f(self._y)
            reduced = v.reduce(original_f**value.denominator()
                               / pi**value.numerator())
            if not reduced or reduced.denominator().degree() != 0:
                raise AssertionError('bug in outgoing_branches: the '
                                     'separating reduction is not a '
                                     'nonzero polynomial')
            factors = list(reduced.numerator().factor())
            if len(factors) != 1:
                raise AssertionError('bug in outgoing_branches: the '
                                     'separating reduction does not have '
                                     'exactly one irreducible factor')
            point = v.residue_field().valuation(factors[0][0])
            branch = (v, point)
            if branch not in branches:
                branches.append(branch)
        return tuple(branches)

    def _initialize(self, F, tree, indices, y, values=None):
        """Store validated construction data, without reconstructing them."""
        self._function_field = F
        self._tree = tree
        self._component_vertices = indices
        self._y = y
        if values is None:
            values = tuple(self._field_valuation(tree.vertices[i].valuation)
                           for i in indices)
        self._valuations = values
        self._root = self._valuations[indices.index(tree.root)]

    def _field_valuation(self, v):
        """Transport an auxiliary presentation using Sage's field factory."""
        F = self._function_field
        w = F.valuation(v)
        if self._y == F.gen():
            return w
        return F.valuation((w, F.hom(F.gen()**2/self._y), F.hom(self._y)))

    def _repr_(self):
        suffix = '' if len(self._valuations) == 1 else 's'
        return ('Model of the projective line with '
                f'{len(self._valuations)} component valuation{suffix}')


@dataclass
class ValuationTreeVertex:
    r"""A discoid or a type-I endpoint in a rooted valuation tree.

    INPUT:

    - ``valuation`` -- an inductive valuation or pseudovaluation
    - ``parent`` -- a vertex index or ``None`` (default)
    - ``children`` -- a list of vertex indices (default empty)

    The valuation is assumed to be an inductive valuation or pseudovaluation
    on the polynomial ring underlying the tree, and to restrict to the fixed 
    `p`-adic valuation of the base field. ``parent`` and ``children`` store 
    the indices of the parent and children of this vertex; the root has parent 
    ``None``.

    OUTPUT:

    A vertex record with the supplied valuation and incidence.

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     ValuationTreeVertex)
        sage: R.<t> = QQ[]
        sage: v = GaussValuation(R, QQ.valuation(5))
        sage: a = ValuationTreeVertex(v)
        sage: a.valuation is v, a.parent, a.children
        (True, None, [])
    """

    valuation: object
    parent: object = None
    children: list = field(default_factory=list)


class ValuationTree(SageObject):
    r"""A finite rooted tree of inductive valuations and pseudovaluations.

    Let `K` be a number field, `v_K` a `p`-adic valuation on `K` and `R=K[x]`
    a polynomial ring over `K`. The inductive valuations and pseudovaluations
    on `R` extending `v_K` form a partially ordered set, with the Gauss
    valuation as its least element, and the infinite pseudovaluations as 
    maximal elements. This partially ordered set has two additional properties:

    - two elements have a unique infimum,
    - the subset of elements bounded from above by a given element is
      totally ordered.

    Any finite nonempty set `V` of such valuations which is closed under taking
    infima is called a *valuation tree*. It has a unique minimal element
    `v_0\in V`, which we call the *root*. Let `E` be the incidence relation
    induced by taking immediate successors. Then the graph `(V,E)` is indeed
    a tree in the usual sense.

    The present class represents such valuation trees as a dynamic data
    structure.

    INPUT:

    - ``root`` -- an inductive valuation or pseudovaluation on `K[x]`

    Here `K` is a number field and the restriction of ``root`` to `K`
    is a `p`-adic valuation `v_K`.

    OUTPUT:

    A valuation tree consisting of the single vertex ``root``. 
    
    The attribute ``polynomial_ring`` is the common domain `R` of all vertex 
    valuations. The public list ``vertices`` contains 
    :class:`ValuationTreeVertex` records, each with a ``valuation``, a 
    ``parent`` index and a list of ``children`` indices. The root has
    parent ``None``. All vertices use the same polynomial ring and
    constant valuation.

    The attribute ``root`` is the current root index; ``gauss`` is the
    Gauss valuation, which need not occur among the vertices.

    :meth:`insert_valuation` adds a valuation and any missing infima,
    updates incidence and returns its index. Existing indices remain unchanged
    during insertion and completion, although parents and the root can change.
    Both operations modify the tree in place.


    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     ValuationTree)
        sage: R.<t> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(5))
        sage: tree = ValuationTree(vg)
        sage: tree.polynomial_ring
        Univariate Polynomial Ring in t over Rational Field
        sage: i = tree.insert_valuation(vg.augmentation(t, 2))
        sage: j = tree.insert_valuation(vg.augmentation(t, 1))
        sage: tree.vertices[i].parent == j
        True
        sage: tree.vertices[tree.root].valuation is vg
        True
        sage: tree.vertices[j].children
        [1]
    """

    def __init__(self, root):
        if not isinstance(root, (FiniteInductiveValuation,
                                 InfiniteInductiveValuation)):
            raise TypeError('root must be an inductive polynomial valuation '
                            'or pseudovaluation')
        self.polynomial_ring = root.domain()
        vK = root.restriction(self.polynomial_ring.base_ring())
        _check_constant_valuation(vK)
        self.gauss = GaussValuation(self.polynomial_ring, vK)
        self.vertices = [ValuationTreeVertex(root)]
        self.root = 0

    def insert_valuation(self, v):
        r"""Return the index of `v` after adjoining it to the tree.

        INPUT:

        - ``v`` -- an inductive valuation or pseudovaluation

        The valuation or pseudovaluation `v` must be defined on the
        same polynomial ring underlying this tree and extend the same constant
        valuation. These conditions are checked.

        OUTPUT:

        The index of the vertex representing the valuation `v` in the 
        enlarged tree.

        If `v` is not already a vertex, a new vertex representing `v` and possibly
        additional vertices which keep the tree closed under taking infima, 
        are inserted. 

        ALGORITHM:

        Insert the missing infima with existing vertices. Follow child links
        to the greatest existing valuation below `v`, then attach `v` there,
        moving any children above `v` under it. If `v` lies below the root,
        it becomes the new root. Existing vertex indices are preserved.

        The predecessors of `v` form a chain, so this descent finds its parent.
        Infimum closure ensures that the other branches are incomparable
        with `v` and keep their incidence.


        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ValuationTree)
            sage: R.<t> = QQ[]
            sage: G = GaussValuation(R, QQ.valuation(5))
            sage: tree = ValuationTree(G)
            sage: i = tree.insert_valuation(G.augmentation(t, 1))
            sage: tree.vertices[i].parent == tree.root
            True
        """
        if not isinstance(v, (FiniteInductiveValuation,
                              InfiniteInductiveValuation)):
            raise TypeError('v must be an inductive polynomial valuation '
                            'or pseudovaluation')
        if v.domain() is not self.polynomial_ring:
            raise ValueError('v must have the same domain as the tree valuations')
        K = self.polynomial_ring.base_ring()
        if v.restriction(K) != self.gauss.restriction(K):
            raise ValueError('v must have the same constant restriction '
                             'as the tree valuations')
        for i, vertex in enumerate(self.vertices):
            if _equal(v, vertex.valuation):
                return i
        for vertex in tuple(self.vertices):
            w = vertex.valuation
            if not v <= w and not w <= v:
                self.insert_valuation(valuation_infimum(v, w))
        parent = None
        children = [self.root]
        while True:
            predecessor = next((i for i in children
                                if self.vertices[i].valuation <= v), None)
            if predecessor is None:
                break
            parent = predecessor
            children = self.vertices[parent].children
        successors = [i for i in children
                      if v <= self.vertices[i].valuation]
        index = len(self.vertices)
        self.vertices.append(ValuationTreeVertex(v, parent, successors))
        if parent is None:
            self.root = index
        else:
            self.vertices[parent].children = [
                i for i in children if i not in successors] + [index]
        for i in successors:
            self.vertices[i].parent = index
        return index

    def complete_path(self, lower, upper):
        r"""Insert the finite geometric jumps on a comparable tree path.

        INPUT:

        - ``lower`` -- a vertex index or ``None``
        - ``upper`` -- a vertex index

        The lower endpoint must be finite and lie below the upper endpoint,
        which may be finite or type I. A lower endpoint of ``None`` means
        Gauss, which need not be a vertex of the tree. An invalid
        endpoint order raises ``ValueError``.

        OUTPUT:

        The tuple of indices of the vertices added to the tree.
        
        The missing component jumps from ``lower`` (inclusive) to ``upper``
        (exclusive) are computed by :func:`component_jumps` and inserted
        using :meth:`insert_valuation`. When ``lower`` is ``None``, Gauss
        itself may be added if it is a component jump.


        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ValuationTree)
            sage: R.<t> = QQ[]
            sage: G = GaussValuation(R, QQ.valuation(5))
            sage: a = G.augmentation(t, 1/2)
            sage: tree = ValuationTree(G)
            sage: i = tree.insert_valuation(a.augmentation(t^2+5, 2))
            sage: tree.complete_path(None, i)
            (2,)
        """
        first = len(self.vertices)
        lo = None if lower is None else self.vertices[lower].valuation
        for w in component_jumps(self.vertices[upper].valuation, v_0=lo):
            self.insert_valuation(w)
        return tuple(range(first, len(self.vertices)))

    def copy(self):
        r"""Return an independent tree with the same indices and valuations.

        Vertex records and their child lists are copied. Native Sage
        valuation objects are shared; tree operations do not modify them.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ValuationTree)
            sage: R.<t> = QQ[]
            sage: G = GaussValuation(R, QQ.valuation(5))
            sage: tree = ValuationTree(G)
            sage: other = tree.copy()
            sage: i = other.insert_valuation(G.augmentation(t, 1))
            sage: len(tree.vertices), len(other.vertices)
            (1, 2)
        """
        tree = type(self).__new__(type(self))
        tree.polynomial_ring = self.polynomial_ring
        tree.gauss = self.gauss
        tree.root = self.root
        tree.vertices = [replace(v, children=list(v.children))
                         for v in self.vertices]
        return tree

    def subtree(self, indices):
        r"""Return the subtree generated by the selected vertices.

        INPUT:

        - ``indices`` -- an iterable of vertex indices

        The selection must be nonempty.

        OUTPUT:

        A pair ``(tree, vertex_map)`` consisting of the infimum closure of
        the selected vertices and a dictionary mapping only the selected
        old indices to their new indices.

        The returned tree is independent of the source. Repeated indices
        are ignored. Vertex numbering is not preserved.

        ALGORITHM: start with the first selected valuation and insert
        the others using :meth:`insert_valuation`.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ValuationTree)
            sage: R.<x> = QQ[]; vg = GaussValuation(R, QQ.valuation(5))
            sage: tree = ValuationTree(vg)
            sage: i = tree.insert_valuation(vg.augmentation(x-5, 2))
            sage: j = tree.insert_valuation(vg.augmentation(x+5, 2))
            sage: small, vertex_map = tree.subtree([i, j])
            sage: len(small.vertices), set(vertex_map) == {i, j}
            (3, True)
            sage: small.vertices[small.root].valuation(x)
            1
        """
        indices = _vertex_indices(self, indices)
        tree = type(self)(self.vertices[indices[0]].valuation)
        mapping = {indices[0]: tree.root}
        for i in indices[1:]:
            mapping[i] = tree.insert_valuation(self.vertices[i].valuation)
        return tree, mapping

    def permanent_completion(self, indices=None):
        r"""Return the indices added by permanent completion of the tree.

        INPUT:

        - ``indices`` -- an iterable of vertex indices or ``None`` (default)

        When indices are supplied, all other paths are assumed to have
        already been completed. Upper endpoints may be finite or infinite.

        OUTPUT:

        A tuple of indices of the vertices added by permanent completion.

        This method enlarges the tree in place, completing paths to the
        supplied vertices or, by default, to its leaves. Completion of a
        :class:`ModelOfProjectiveLine` returns a new model instead.

        TODO: Justify why completing the original root-to-leaf paths
        already gives permanent completion, without revisiting newly
        inserted geometric vertices.

        ALGORITHM: call :meth:`complete_path` with lower endpoint ``None``
        for each original leaf, or each supplied index. Added vertices
        need not be processed again.

        EXAMPLES::

            sage: from wd_representations_of_curves.models_of_projective_line import (
            ....:     ValuationTree)
            sage: R.<t> = QQ[]
            sage: G = GaussValuation(R, QQ.valuation(5))
            sage: a = G.augmentation(t, 1/2)
            sage: tree = ValuationTree(G)
            sage: i = tree.insert_valuation(a.augmentation(t^2+5, 2))
            sage: tree.permanent_completion()
            (2,)
        """
        first = len(self.vertices)
        if indices is None:
            indices = [i for i, vertex in enumerate(self.vertices)
                       if not vertex.children]
        for index in tuple(indices):
            self.complete_path(None, index)
        return tuple(range(first, len(self.vertices)))

    def _repr_(self):
        noun = 'vertex' if len(self.vertices) == 1 else 'vertices'
        return f'Rooted valuation tree with {len(self.vertices)} {noun}'


# -----------------------------------------------------------------------------
# Public valuation constructions
# -----------------------------------------------------------------------------


def polynomial_valuation(v, n=0):
    r"""Return an inductive valuation representing a discrete valuation.

    INPUT:

    - ``v`` -- a discrete valuation on a rational function field `F=K(x)`
    - ``n`` -- an integer (default zero)

    The valuation `v` must be induced by a finite inductive
    valuation `w` in the coordinate `\pi^m x`, with `n\geq m`. Here `\pi` is 
    a uniformizer of the base valuation `v_K` (the restriction of `v` to `K`).

    OUTPUT:

    The valuation `q(y)\mapsto v(q(\pi^n x))`, as a finite inductive valuation
    on ``F._ring``, with the generator interpreted as `y`.
    

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     polynomial_valuation)
        sage: F.<x> = FunctionField(QQ)
        sage: G = GaussValuation(F._ring, QQ.valuation(5))
        sage: polynomial_valuation(F.valuation(G), n=1)(F._ring.gen())
        1
    """
    if (not QQ.has_coerce_map_from(parent(n))
            or QQ(n).denominator() != 1):
        raise ValueError('scaling must be an exact integer')
    w, m = _inductive_presentation(v)
    k = QQ(n)-m
    if k < 0:
        raise NotImplementedError('scaling must be at least the '
                                  'presentation exponent')
    if not k:
        return w
    vK = w.restriction(w.domain().base_ring())
    gauss = GaussValuation(w.domain(), vK)
    c = vK.uniformizer()**k
    shift = vK(c)
    y = w.domain().gen()
    result = gauss.augmentation(y, shift)
    for step in reversed(w.augmentation_chain()[:-1]):
        phi = step.phi()
        d = phi.degree()
        transformed = c**d * phi(y/c)
        value = step(phi)+d*shift
        result = result.augmentation(transformed, value)
    return result


def valuation_on_augmentation_path(v, f, s):
    r"""Return the first valuation `w` on `[v_G,v]` with `w(f)=s`.

    Here `v_G` is the Gauss valuation.

    INPUT:

    - ``v`` -- an inductive valuation or pseudovaluation
    - ``f`` -- a nonzero polynomial, element of the domain of `v`
    - ``s`` -- a rational number

    It is assumed that `v_G(f)\leq s \leq v(f)`; otherwise a ValueError
    is raised. 

    OUTPUT:

    The least valuation `w` on the interval `[v_G,v]` satisfying
    `w(f)=s`, as a finite inductive valuation on the same ring.


    ALGORITHM:

    If `v_G(f)=s` then we return `v_G`. Otherwise, write the augmentation
    chain of `v` as

    .. MATH::

        v = [v_0,v_1(\phi_1)=t_1,\ldots,v_n(\phi_n)=t_n],

    with `v_0=v_G`. Find the smallest index `i` such that 
    `v_{i-1}(f)<s\leq v_i(f)`. Choose the least rational number `t`,
    `v_{i-1}(\phi_i)<t\leq t_i`, such that
    `w:=[v_{i-1},w(\phi_i)=t]` has the property `w(f)=s`.
    
    To find `t`, write

    .. MATH::

        f = \sum_k f_k\phi_i^k,

    with `\deg(f_k)<\deg(\phi_i)`. Then 

    .. MATH::

        w(f) = \min_k (v_{i-1}(f_k) + k\cdot t).

    As a function in `t` it is continuous, nondecreasing and piecewise linear
    on the interval `[v_{i-1}(\phi_i),t_i]`. By choice of `i`, `s` lies between
    its values at the endpoints. Solve for the least `t` with `w(f)=s`.


    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     valuation_on_augmentation_path)
        sage: R.<x> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(5))
        sage: upper = vg.augmentation(x, 2)
        sage: v = valuation_on_augmentation_path(upper, x^2+5, 1)
        sage: expected = vg.augmentation(x, 1/2)
        sage: v <= expected and expected <= v
        True
        sage: valuation_on_augmentation_path(upper, x, 3)
        Traceback (most recent call last):
        ...
        ValueError: level is not attained on the augmentation path
    """
    if not isinstance(v, (FiniteInductiveValuation, InfiniteInductiveValuation)):
        raise TypeError('v must be an inductive polynomial valuation '
                        'or pseudovaluation')
    vK = v.restriction(v.domain().base_ring())
    _check_constant_valuation(vK)
    gauss = GaussValuation(v.domain(), vK)
    f = v.domain()(f)
    if not f:
        raise ValueError('a nonzero polynomial is required')
    if not QQ.has_coerce_map_from(parent(s)):
        raise ValueError('level must be an exact rational number')
    s = QQ(s)
    if not gauss(f) <= s <= v(f):
        raise ValueError('level is not attained on the augmentation path')
    chain = list(reversed(v.augmentation_chain()))
    if chain[0](f) == s:
        return chain[0]
    for lower, higher in zip(chain, chain[1:]):
        if lower(f) < s <= higher(f):
            phi = higher.phi()
            coefficients = []
            remainder = f
            while remainder:
                remainder, coefficient = remainder.quo_rem(phi)
                coefficients.append(coefficient)
            t = max((s-lower(c))/i
                    for i, c in enumerate(coefficients) if i and c)
            result = lower.augmentation(phi, t)
            if result(f) == s and result <= v:
                return result
            break
    raise AssertionError('bug in valuation_on_augmentation_path: '
                         'could not realize a level within the validated '
                         'endpoint bounds')


def valuation_infimum(v_1, v_2):
    r"""Return the infimum of two inductive valuations or pseudovaluations.
 
    INPUT:

    - ``v_1``, ``v_2`` -- inductive valuations or pseudovaluations

    Both valuations must be defined on the same polynomial ring `K[x]`
    and extend the same discrete valuation `v_K` on `K`. 

    OUTPUT:

    An inductive valuation or pseudovaluation representing `\inf(v_1,v_2)`.
    The result is a pseudovaluation exactly when both inputs are the same
    pseudovaluation.


    ALGORITHM:

    If `v_1,v_2` are comparable, return the least one of the two. Otherwise, 
    let `f\in K[x]` be the key polynomial from the last augmentation step 
    defining `v_2`. Then `w:=\inf(v_1,v_2)` is the unique inductive valuation 
    with `w\leq v_2` and `w(f)=v_1(f)`. Thus `w` can be constructed using  
    :func:`valuation_on_augmentation_path`. 

    TODO: Prove that the truncation is the greatest lower bound,
    independently of the selected last key polynomial and its
    inductive presentation.


    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     valuation_infimum)
        sage: R.<x> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(5))
        sage: v = vg.augmentation(x^2+7, 2)
        sage: w = vg.augmentation(x^2-3, 2)
        sage: expected = vg.augmentation(x^2+2, 1)
        sage: u = valuation_infimum(v, w)
        sage: u <= expected and expected <= u
        True
        sage: valuation_infimum(expected, v) is expected
        True
        sage: u = vg.augmentation(x, infinity)
        sage: valuation_infimum(u, u) is u
        True
    """
    if any(not isinstance(v, (FiniteInductiveValuation,
                              InfiniteInductiveValuation))
           for v in (v_1, v_2)):
        raise TypeError('v_1 and v_2 must be inductive polynomial valuations '
                        'or pseudovaluations')
    if v_1.domain() is not v_2.domain():
        raise ValueError('v_1 and v_2 must have the same domain')
    K = v_1.domain().base_ring()
    vK = v_1.restriction(K)
    if v_2.restriction(K) != vK:
        raise ValueError('v_1 and v_2 must have the same constant restriction')
    _check_constant_valuation(vK)
    if v_1 <= v_2:
        return v_1
    if v_2 <= v_1:
        return v_2
    f = v_2.phi()
    infimum = valuation_on_augmentation_path(v_2, f, v_1(f))
    if not (infimum <= v_1 and infimum <= v_2):
        raise AssertionError('bug in valuation_infimum: the computed '
                             'valuation is not a lower bound of both inputs')
    return infimum


def component_jumps(v_1, *, v_0=None):
    r"""Compute the component jumps on a valuation interval.

    Consider inductive valuations or pseudovaluations `v_0\leq v_1` on a
    polynomial ring `K[x]`, extending a fixed `p`-adic valuation on `K`.

    A valuation `v` with `v_0\leq v<v_1` is called a *component jump* if there
    exists a finite extension `L/K` and an extension of `v` to `L[x]` which
    is the infimum of two distinct extensions of `v_1` to `L[x]`.

    INPUT:

    - ``v_1`` -- an inductive valuation or pseudovaluation 
    - ``v_0`` -- a finite inductive polynomial valuation or ``None``
      (default)

    The valuations must satisfy `v_0\leq v_1`, be defined on the same
    polynomial ring `K[x]` and restrict to the same `p`-adic valuation `v_K`.
    These conditions are checked. If ``v_0`` is not given, we let `v_0`
    be the Gauss valuation with respect to `v_K`.

    OUTPUT:

    A list of the component jumps in `[v_0,v_1)`, in decreasing order,
    represented by finite inductive valuations.

    ALGORITHM:

    The valuation `v_1` can be represented by the discoid

    .. MATH::

        D_1 = D(f,s_1) = \{ v \mid v(f)\geq s_1\},

    where `f\in K[x]` is the last key polynomial defining `v_1` and
    `s_1=v_1(f)` (note that `s_1=\infty` if `v_1` is an infinite 
    pseudovaluation). An arbitrary inductive valuation `v\in [v_0,v_1]` 
    then corresponds to the discoid `D(f,t)`, with 
    `s_0:=v_0(f)\leq t\leq s_1`.

    A value `t` corresponds to a component jump if the discoid `D(f,t)` 
    splits into `m` discs over the algebraic closure `K^{\rm alg}`, while
    `D(f,t')` splits into `>m` disks for any `t'>t`.  

    Form `F=f(x+T)=\sum_i c_i(x)T^i` and its lower Newton polygon `N` with
    respect to `v_1`. We claim that `t` with `s_0\leq t<s_1` corresponds to a 
    component jump if and only if there exists an edge from `(i,a)` to `(j,b)`
    with slope `-r=(b-a)/(j-i)` such that 

    .. MATH::

        t=a+ir=\frac{ja-ib}{j-i}.

    In other words, `v` is a component jump if and only if `t` is the 
    intercept with the vertical axis of an edge of the Newton polygon `N`. 

    For these values of `t` in the interval `[s_0,s_1)` we realize the 
    corresponding valuation with `v(f)=t` using 
    :func:`valuation_on_augmentation_path`.

    PROOF OF THE CLAIM:

    Let us first assume that `s_1=\infty`.

    Let `L/K` be the splitting field of `f` and write 
    `f=\prod_{k=1}^n(x-\alpha_k)` with `\alpha_k\in L`. Then

    .. MATH::

        v_1(g) = v_L(g(\alpha_1)),

    for all `g\in K[x]`. This shows that the Newton polygon `N` is also the
    Newton polygon of `f(\alpha_1+T)\in L[T]` with respect to `v_L`. It
    follows that the finite negative slopes of `N` are precisely the values

    .. MATH::

            d_k:=v_K(\alpha_1-\alpha_k), \quad k=2,\ldots,n.

    Set `d_1=\infty`, corresponding to the root `T=0`.
    
    Consider a valuation `v<v_1` and assume that its discoid `D_v` 
    splits over `K^{\rm alg}` into closed disks of radius `r`. Then `v`
    is a component jump for `v_1` if and only if `r=d_k` for some `k>1`.
    
    Let `\tilde{v}` be the extension of `v` to `L[x]` corresponding 
    to the disk of radius `r` containing `\alpha_1`. Then 

    .. MATH::

        \tilde{v}(x-\beta) = \min(r, v_{K}(\beta-\alpha_1)),

    for all `\beta\in L`. In particular, `r=\tilde{v}(x-\alpha_1)`. 
    It follows that

    .. MATH::

        v(f) = \sum_k \tilde{v}(x-\alpha_k) = \sum_k \min(r,d_k).

    By the above, `v` is a component jump if and only if `r=d_k` for some `k`, 
    which means that `r` is a kink of the piecewise affine function 

    .. MATH::

        \mu(r):=\sum_{k=1}^n\min(r,d_k).

    An edge of `N` of slope `-r` has vertical intercept

    .. MATH::

        \sum_{d_k<r}d_k+r\,\#\{k\mid d_k\geq r\}=\mu(r)=v(f).

    This proves the claim in the case `s_1=\infty`.

    For finite `s_1`, put `v_\infty=[v_1,v_\infty(f)=\infty]`, and let
    `N_\infty` be the corresponding Newton polygon. Since
    `\deg(c_i)<\deg(f)` for `i>0`, we have `v_1(c_i)=v_\infty(c_i)`;
    see [Rueth2014]_, Definition 4.62(i), pp. 44--45.
    Thus `N` is obtained by adjoining `(0,s_1)` to `N_\infty` and taking
    the lower convex hull. The edges with vertical intercept `t<s_1`
    remain unchanged; the initial edge has intercept `s_1`.
    Geometrically, replacing the roots of `f` by the discs defining `v_1`
    preserves their pairwise infima below level `s_1`. Hence the component
    jumps in `[v_0,v_1)` are exactly those supplied by the infinite case.

    TODO: Justify the parametrization by the last key polynomial and
    the preservation of geometric infima below `s_1` in the finite
    augmentation argument.

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     component_jumps)
        sage: R.<x> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(2))
        sage: a = vg.augmentation(x, 1/2)
        sage: upper = a.augmentation(x^2+2, 4)
        sage: [v(x^2+2) for v in component_jumps(upper)]
        [3]
        sage: component_jumps(vg)
        []
    """
    if not isinstance(v_1, (FiniteInductiveValuation,
                            InfiniteInductiveValuation)):
        raise TypeError('v_1 must be an inductive polynomial valuation '
                        'or pseudovaluation')
    vK = v_1.restriction(v_1.domain().base_ring())
    _check_constant_valuation(vK)
    if v_0 is None:
        v_0 = GaussValuation(v_1.domain(), vK)
    else:
        if not isinstance(v_0, FiniteInductiveValuation):
            raise TypeError('v_0 must be a finite inductive polynomial valuation')
        if v_0.domain() is not v_1.domain():
            raise ValueError('v_0 and v_1 must have the same domain')
        if v_0.restriction(v_1.domain().base_ring()) != vK:
            raise ValueError('v_0 and v_1 must have the same constant restriction')
    if not v_0 <= v_1:
        raise ValueError('v_0 must lie below v_1')
    f = v_1.phi()
    s_0 = v_0(f)
    s_1 = v_1(f)
    R = v_1.domain()
    T = PolynomialRing(R, 'T').gen()
    F = f(R.gen()+T)
    polygon = NewtonPolygon([(i, v_1(c)) for i, c in enumerate(F)])
    vertices = polygon.vertices()
    levels = [(j*a-i*b)/(j-i)
              for (i, a), (j, b) in zip(vertices, vertices[1:])]
    return [valuation_on_augmentation_path(v_1, f, t)
                      for t in levels if t>= s_0 and t < s_1]


def integral_model_of_polynomial(F, v_K, f):
    r"""Return an integral model of a polynomial in a function field.

    INPUT:

    - ``F`` -- a rational function field `K(x)`
    - ``v_K`` -- a discrete valuation on the base field `K` of `F`
    - ``f`` -- a nonzero element of `F` which is a polynomial in the generator `x`

    A polynomial in ``F._ring`` is also accepted.

    OUTPUT:

    A pair `(g, y)`, where `g` is a monic polynomial with coefficients in `K`, 
    integral with respect to `v_K`, and `y\in F` is an element of the form

    .. MATH::

        y = \pi^n x,

    where `\pi` is a uniformizer for `v_K` and `n\in\mathbb{Z}`. The 
    requirement on `g,y` is that 

    .. MATH::

         f = c\cdot g(y)

    for a constant `c\in K^\times` and, moreover, that `n` is minimal with the
    property that such a model of `f` exists.

    For a nonzero monomial, including a constant, every integer `n` works;
    in this case we choose `n=0`.

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     integral_model_of_polynomial)
        sage: F.<x> = FunctionField(QQ)
        sage: vK = QQ.valuation(5)
        sage: f = (x-1)*(5*x-1)*(x-5)
        sage: g, y = integral_model_of_polynomial(F, vK, f)
        sage: g, y
        (x^3 - 31*x^2 + 155*x - 125, 5*x)
        sage: f/g(y)
        1/25
        sage: integral_model_of_polynomial(F, vK, (x-5)*(x-10))
        (x^2 - 3*x + 2, 1/5*x)
        sage: integral_model_of_polynomial(F, vK, 2*x^3)
        (x^3, x)
        sage: integral_model_of_polynomial(F, vK, F(5))
        (1, x)
    """
    _check_function_field(F)
    if v_K.domain() is not F.constant_field():
        raise ValueError('constant valuation has the wrong domain')
    _check_constant_valuation(v_K)
    if parent(f) is not F and parent(f) is not F._ring:
        raise ValueError('f must belong to the specified field '
                         'or its polynomial ring')
    f = F(f)
    if f.denominator().degree() != 0:
        raise ValueError('f must be polynomial')
    if not f:
        raise ValueError('f must be nonzero')
    h = F._ring(f.numerator() / f.denominator()[0])
    h = h.monic()
    d = h.degree()
    pi = v_K.uniformizer()
    s = v_K(pi)
    n = max((-v_K(a)/((d-i)*s)
             for i, a in enumerate(h) if i < d and a), default=QQ(0)).ceil()
    c = pi**n
    g = c**d * h(F._ring.gen()/c)
    return g, c*F.gen()


def geometric_root_count(v, g):
    r"""Return the number of roots of `g` in a geometric disc of `v`.

    INPUT:

    - ``v`` -- a finite inductive polynomial valuation
    - ``g`` -- a nonzero squarefree polynomial in the domain of `v`

    The valuation presentation, domain and squarefreeness are checked.

    OUTPUT:

    The number of roots of `g` contained in each geometric component
    of the discoid `D_v`, including zero. A nonzero constant returns zero.

    ALGORITHM:

    We can check whether `D_v` contains any zero of `g` using Sage's native
    method ``v.is_equivalence_unit``. We may therefore assume that the 
    number of zeroes is positive. In particular, `g` is nonconstant.

    Write `G:=g(x+T)=\sum_i c_i(x)T^i` and let `N` be its Newton
    polygon with respect to `v`. Then the number of zeroes of `g` in any
    geometric component of `D_v` is equal to the horizontal length of the
    leftmost edge of `N`. 
    
    To see this, let `L/K` be a finite extension splitting `g`, and `D_v`. 
    Let `\tilde{D}` be a component of `D_{v,L}`, a disc with center `\beta\in L` 
    and radius `r`. The extension `\tilde{v}` of `v` to `L[x]` corresponding to
    `\tilde{D}` is characterized by

    .. MATH::

        \tilde{v}(x-\alpha) = \min(r,v_L(\alpha-\beta)),

    for all `\alpha\in L`.

    Write `g=a\prod_i (x-\alpha_i)`, with `a\in K^\times` and
    `\alpha_i\in L`. As `g` is squarefree, the `\alpha_i` are pairwise
    distinct. Since

    .. MATH::

        G = a\prod_i (T-(\alpha_i-x)),

    the slopes of `N`, with multiplicities according to their horizontal 
    lengths, are

    .. MATH::

        -\tilde{v}(\alpha_i-x)=-\min(r,v_L(\alpha_i-\beta)).

    A root lies in `\tilde{D}` exactly when
    `v_L(\alpha_i-\beta)\geq r`, hence exactly when the above slope is `-r`.
    All other slopes are larger than `-r`. This proves the claim. 

    EXAMPLES::

        sage: from wd_representations_of_curves.models_of_projective_line import (
        ....:     geometric_root_count)
        sage: R.<x> = QQ[]
        sage: vg = GaussValuation(R, QQ.valuation(5))
        sage: geometric_root_count(vg.augmentation(x+2, 1), x^2+1)
        1
        sage: geometric_root_count(vg, (2/5)*x*(x-1/5))
        1
        sage: geometric_root_count(vg.augmentation(x-2, 1), x*(x-1))
        0
        sage: geometric_root_count(vg, R(5))
        0
    """
    if not isinstance(v, FiniteInductiveValuation):
        raise TypeError('v must be a finite inductive polynomial valuation')
    if parent(g) is not v.domain():
        raise ValueError('g must belong to the domain of v')
    if not g or not g.is_squarefree():
        raise ValueError('g must be a nonzero squarefree polynomial')
    if v.is_equivalence_unit(g):
        return ZZ(0)
    R = v.domain()
    T = PolynomialRing(R, 'T').gen()
    vertices = NewtonPolygon([(i, v(c))
                              for i, c in enumerate(g(R.gen()+T))
                              if c]).vertices()
    return ZZ(vertices[1][0]-vertices[0][0])


# -----------------------------------------------------------------------------
# Private technical helpers
# -----------------------------------------------------------------------------


def _check_function_field(F):
    """Check the exact field presentation supported by this module."""
    if (not isinstance(F, RationalFunctionField)
            or F.constant_field() not in NumberFields()):
        raise NotImplementedError('a rational function field over a number '
                                  'field is required')


def _vertex_indices(tree, indices):
    """Validate and deduplicate indices, retaining the supplied order."""
    if indices is None:
        indices = range(len(tree.vertices))
    try:
        result = tuple(dict.fromkeys(integer_index(i) for i in indices))
    except TypeError:
        raise ValueError('vertex indices must be integers') from None
    if not result:
        raise ValueError('a nonempty set of vertex indices is required')
    if any(i < 0 or i >= len(tree.vertices) for i in result):
        raise ValueError('vertex index out of range')
    return result


def _inductive_presentation(v):
    """Read Sage's finite presentation and any uniformizer-power coordinate map.

    Sage 10.8 does not implement restriction to the polynomial ring for
    mapped function-field valuations, nor public accessors for their maps.
    Keep the dependency on its three presentation attributes here.
    """
    F = v.domain()
    _check_function_field(F)
    K = F.constant_field()
    vK = v.restriction(K)
    _check_constant_valuation(vK)
    pi = vK.uniformizer()
    s = vK(pi)
    exponent = 0
    while isinstance(v, FunctionFieldMappedValuation_base):
        a = v._to_base(F.gen())/F.gen()
        try:
            a = K(a)
        except (TypeError, ValueError):
            raise NotImplementedError('only uniformizer-power coordinate scalings '
                                      'are supported') from None
        if not a or vK(a)/s not in ZZ or a != pi**(vK(a)/s):
            raise NotImplementedError('only uniformizer-power coordinate scalings '
                                      'are supported')
        if (v._base_valuation.domain() is not F
                or v._from_base(F.gen()) != F.gen()/a):
            raise NotImplementedError('coordinate maps must be inverse '
                                      'automorphisms of the same field')
        exponent -= ZZ(vK(a)/s)
        v = v._base_valuation
    w = v.restriction(F._ring)
    if not isinstance(w, FiniteInductiveValuation):
        raise TypeError('v must be induced by a finite inductive '
                        'polynomial valuation')
    return w, exponent


def _equal(v, w):
    """Compare valuations, allowing different key-polynomial presentations."""
    return v <= w and w <= v

