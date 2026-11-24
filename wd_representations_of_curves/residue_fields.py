r"""Residue function fields of arithmetic components
=================================================

Let `K` be a number field with a nonarchimedean valuation, and let
`F/K` be a regular function field of one variable. A type-II valuation
`v` on `F` has residue field `\kappa(v)` of transcendence degree one.
The smooth projective curve with this function field is a component
of the normalization of the reduced special fibre; see Section 3.1
of the manuscript. After a constant extension `(M,v_M)/(K,v_K)`,
each compatible extension `w` of `v` induces inclusions
`\kappa(v)\longrightarrow\kappa(w)` and `k_M\longrightarrow\kappa(w)`.
For a presentation over `K(x)`, there is also the inclusion from the
residue field of `w|_{M(x)}`. These maps are obtained by lifting,
embedding in `FM`, and reducing. Their finite-field embeddings matter:
the cardinalities of the constant fields do not determine the maps.
For a finite cover over `K`, the same construction gives the induced
residue inclusion of each extended component valuation, with `k_K` as
the unchanged arithmetic base; see Section 4 and the
:mod:`~wd_representations_of_curves.covers` adapter.

A presentation of `\kappa(w)` as `k'(t)[z]/(h)` may be inseparable
over `k'(t)`. Since the finite field `k'` is perfect, a change of
transcendental generator gives a separable presentation of the same
function field. This is a change of coordinates, not a separable
closure or a replacement of the residue field by a different field.
Neither `k'` nor `k_M` is asserted to be the full constant field.

The *field of constants* `k_w` is the algebraic closure of the finite
field `k_M` in `\kappa(w)`. The arithmetic component is geometrically
connected exactly when `[k_w:k_M]=1`. Viewed over `k_w`, its function
field defines a smooth projective, geometrically connected curve.
Its genus `g_w` is the dimension of `H^1(\mathcal O)` over `k_w`, as
in MCLF. The sum of geometric genera used in Section 3.4 of the
manuscript is `[k_w:k_M]g_w`, not generally `g_w`.

Write `q=|k_M|` and `d=[k_w:k_M]`. For `a\geq1`, the `a`-th power
of Frobenius fixes `d` geometric components if `d\mid a`, and none
otherwise. In the former case the arithmetic component has
`d\,|C_w(\mathbb F_{q^a})|` rational points, where `C_w/k_w` is
the smooth projective curve and the extension of `k_w` has degree
`a/d`. Otherwise there are no rational points. All conjugate components
have the same count; their actual finite-field inclusions are retained.

IMPLEMENTATION:

``residue_function_field`` returns a native Sage function field over
a genuine finite-field parent, together with both inverse maps. It
reuses the exact coefficient normalization in
:mod:`~wd_representations_of_curves.residual_factorization`
and, when necessary, Sage's simple/separable model construction.
Already suitable native fields are retained. Generic quotient and
fraction parents, including finite quotient constants inside native
function fields, are transported explicitly. Choices of finite-field
roots and of separating coordinates are not canonical.

``ComponentResidueField`` uses a recorded valuation extension's scoped
residue, reduction and lift operations. Restriction embeddings are
constructed on request and retained, so their choices remain fixed.
The original extension object and its field-model status are retained.
For constant extensions, the exact embeddings are those required by
:mod:`~wd_representations_of_curves.valuation_extensions`; this module
uses those maps and does not construct embeddings of local completions.
The arithmetic base `k_M` and its actual embedding are accessible through
``constant_base_field`` and ``constant_base_field_embedding``. The
consolidated operation :func:`reduction.base_change_components
<wd_representations_of_curves.reduction.base_change_components>` returns
collections of these same objects after constant extension.
The class computes the full constants by Sage's exact Riemann--Roch
algorithm, normalizes their finite-field parent, and retains their
embedding and the compatible inclusion of `k_M`. Linear algebra over
the separating rational field gives a model over the full constants
with inverse coordinate maps. Genus is computed on that model only;
the original residue field and its restriction maps remain unchanged.
An optional exact factorization callable must be selected explicitly;
no Magma or MCLF import is needed. Calls using the scoped Mac Lane
repair must be serial. Unsupported exact constructions raise an error.
It counts Frobenius-fixed geometric components and rational points
relative to `k_M`. Sage's native zeta/place computation is applied only
to the model over full constants. It includes places at infinity and
uses closed places to obtain counts over extensions, without choosing
new finite-field embeddings. Rational function fields use the
projective-line formula. No outgoing branches are computed.

EXAMPLES::

    sage: from wd_representations_of_curves.residue_fields import (
    ....:     residue_function_field, ComponentResidueField)
    sage: C = Frac(GF(3)['t'])
    sage: D, to_D, from_D = residue_function_field(C)
    sage: from_D(to_D(1/(C.gen()+1))) == 1/(C.gen()+1)
    True
    sage: from wd_representations_of_curves.valuation_extensions import (
    ....:     extend_component_valuation)
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: F.<y> = X.extension(y^2 - (2 + 5*x))
    sage: vX = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    sage: w = extend_component_valuation(vX.extension(F), QQ,
    ....:                                QQ.valuation(5))[0]
    sage: Cw = ComponentResidueField(w)
    sage: Cw
    Component residue field: ...
    sage: kM_map = Cw.residue_embedding(QQ)
    sage: kM_map.domain().cardinality()
    5
    sage: ybar = Cw.reduce(w.embedding(F)(y))
    sage: ybar^2 == 2 and Cw.reduce(Cw.lift(ybar)) == ybar
    True
    sage: ybar^5 != ybar  # A residue constant outside k_M.
    True
    sage: source_map = Cw.residue_embedding(F)
    sage: to_source, from_source = Cw.isomorphisms(F)
    sage: source_map(to_source(w.restriction(F).reduce(y))) == ybar
    True
    sage: Cw.field_of_constants_degree(), Cw.genus()
    (2, 0)
    sage: rho = Cw.field_of_constants_embedding()
    sage: j = Cw.constant_base_field_inclusion()
    sage: rho(j(j.domain().gen())) == kM_map(j.domain().gen())
    True
    sage: [Cw.frobenius_component_count(a) for a in (1, 2, 3, 4)]
    [0, 2, 0, 2]
    sage: [Cw.number_of_rational_points(a) for a in (1, 2, 3, 4)]
    [0, 52, 0, 1252]

The arithmetic component counts are used in [BDWZ2026]_, Lemmas 3.20
and 3.21 (``lem:weight-one1``, ``lem:weight-one2``). Genus and point counts
are delegated to Sage on the model over the full constants.
"""

from sage.all import FunctionField, PolynomialRing, ZZ, matrix
from sage.categories.function_fields import FunctionFields
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)

from .artin_rep import _integer
from .residual_factorization import (
    MacLaneFactorization, normalize_residue_field, _check_maps,
)
from .valuation_extensions import ComponentValuationExtension


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def residue_function_field(C, *, fallback=None):
    r"""Present a residue field as a native separable function field.

    INPUT:

    - ``C`` -- an exact one-variable function field over a finite field,
      possibly presented by generic fraction/quotient parents or towers;
    - ``fallback`` -- exact (default ``None``) residual-factorization callable,
      with the contract of
      :mod:`~wd_representations_of_curves.residual_factorization`.

    OUTPUT:

    ``(D, to_D, from_D)``: a rational field or a simple separable
    extension over a native finite field, and mutually inverse exact
    maps `C\to D` and `D\to C`. The maps are callable, not necessarily
    Sage morphism objects. The chosen finite constant base is not
    asserted to be the full constant field.

    ALGORITHM:

    Normalize generic coefficients and parents with explicit inverse
    maps. Over finite constants, use Sage's ``separable_model`` to
    collapse a tower or replace an inseparable presentation. Compose
    the maps and check both compositions on all tower generators.
    No change is made to an already suitable native simple separable
    field. This does not require a factorization backend unless exact
    arithmetic in the supplied presentation needs the chosen fallback.

    EXAMPLES:

    An inseparable quadratic presentation still describes a rational
    curve. The old coordinate becomes a square in a separable model::

        sage: from wd_representations_of_curves.residue_fields import (
        ....:     residue_function_field)
        sage: B.<x> = FunctionField(GF(2))
        sage: R.<z> = B[]
        sage: C.<u> = B.extension(z^2 - x)
        sage: D, f, g = residue_function_field(C)
        sage: D.is_separable() and f(C(x)) == f(u)^2
        True
        sage: g(f(u/(u+1))) == u/(u+1)
        True

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    Finite constants are perfect, so a one-variable function field admits
    a separating transcendental coordinate. Sage supplies the exact
    simple/separable model and inverse homomorphisms. Composition checks
    on generators verify these constructed maps; they would not prove
    that arbitrary supplied callables are field homomorphisms.
    """
    if (C in FunctionFields()
            and isinstance(C.constant_base_field(), FiniteField)
            and (isinstance(C, RationalFunctionField)
                 or isinstance(C.base_field(), RationalFunctionField))):
        D, to_D, from_D = C, C, C
    else:
        D, to_D, from_D = normalize_residue_field(C, fallback=fallback)
    if (D not in FunctionFields()
            or not isinstance(D.constant_base_field(), FiniteField)):
        raise NotImplementedError(
            'a one-variable residue function field over finite constants '
            'is required')
    if not isinstance(D, RationalFunctionField):
        if (not isinstance(D.base_field(), RationalFunctionField)
                or not D.is_separable()):
            try:
                N, from_N, to_N = D.separable_model()
            except NotImplementedError as error:
                raise NotImplementedError(
                    'Sage cannot construct an exact simple separable '
                    f'model of the normalized residue field {D}') from error
            forward = lambda z: to_N(to_D(z))
            inverse = lambda z: from_D(from_N(z))
            _check_maps(C, N, forward, inverse)
            return N, forward, inverse
    _check_maps(C, D, to_D, from_D)
    return D, to_D, from_D


def model_over_full_constants(D, k, embedding):
    r"""Present a separable function field over its specified full constants.

    INPUT:

    - ``D`` -- native rational field or simple separable field `k_0(x)(y)`;
    - ``k`` -- native finite field, the algebraic closure of `k_0` in ``D``;
    - ``embedding`` -- specified exact embedding of ``k`` into ``D``.

    OUTPUT: ``(G, to_G, from_G)``, a native function field over ``k`` and
    inverse coordinate maps from and to ``D``. In the rational case the
    input field and its identity maps are returned.

    ASSUMPTIONS:

    The supplied constants are full, with a compatible embedding. In the
    rational case ``k`` must already be the constant base of ``D`` and its
    embedding the structural inclusion. Fullness and separability are
    supplied hypotheses. Divisibility of field degrees and both map
    compositions on generators are checked.

    ALGORITHM:

    Put `d=[k:k_0]`, `m=[D:k_0(x)]/d`, and `a=embedding(k.gen())`.
    Express `y^m` in the `k_0(x)`-basis `a^j y^i`, `0\leq j<d`, `0\leq i<m`.
    This gives its equation over `k(x)`. Construct both homomorphisms from
    the specified generator images; when `m=1`, return a rational field.

    MATHEMATICAL JUSTIFICATION:

    Since `D=k(x)(y)` and `[k(x):k_0(x)]=d`, the tower law gives degree
    `m` over `k(x)`. The two power bases give the displayed product basis.
    Its linear relation is the minimal equation of `y` over `k(x)`.
    The supplied constant embedding fixes the inverse coordinate maps.

    PROOF STATUS:

    The construction follows from this basis argument under the supplied
    hypotheses. MCLF BOOK: A full proof is intended for a future revision.

    EXAMPLES::

        sage: from wd_representations_of_curves.residue_fields import (
        ....:     model_over_full_constants)
        sage: B.<x> = FunctionField(GF(3))
        sage: R.<y> = B[]
        sage: D.<y> = B.extension(y^2+1)
        sage: k.<a> = GF(9, modulus=polygen(GF(3))^2+1)
        sage: G, forward, inverse = model_over_full_constants(
        ....:     D, k, k.hom([y], D))
        sage: G.constant_base_field() is k and inverse(forward(y+x)) == y+x
        True
    """
    if isinstance(D, RationalFunctionField):
        return D, D, D
    B = D.base_field()
    base_map = _constant_inclusion(B.constant_base_field(), D, k, embedding)
    d = k.degree() // B.constant_base_field().degree()
    n = D.degree()
    if n % d:
        raise ArithmeticError('constant degree does not divide field degree')
    m = n // d
    _, _, vector = D.free_module()
    a, y = embedding(k.gen()), D.gen()
    basis = matrix(B, [vector(y**i*a**j)
                       for i in range(m) for j in range(d)])
    coefficients = basis.solve_left(vector(y**m))
    T = FunctionField(k, 'x_c')
    to_T = B.hom(T.gen(), base_morphism=base_map)
    cs = [sum(to_T(coefficients[i*d+j])*k.gen()**j for j in range(d))
          for i in range(m)]
    to_D = T.hom(D(B.gen()), base_morphism=embedding)
    if m == 1:
        G, y_G, from_G = T, cs[0], to_D
    else:
        z = PolynomialRing(T, 'y_c').gen()
        G = T.extension(z**m-sum(cs[i]*z**i for i in range(m)), 'y_c')
        y_G = G.gen()
        from_G = G.hom(y, base_morphism=to_D)
    to_G = D.hom(y_G, base_morphism=B.hom(
        G(T.gen()), base_morphism=G.coerce_map_from(k)*base_map))
    _check_maps(D, G, to_G, from_G)
    return G, to_G, from_G


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class ComponentResidueField:
    r"""The residue function field of a compatible component valuation.

    INPUT:

    - ``extension`` -- ``ComponentValuationExtension`` returned by
      ``extend_component_valuation`` or ``cover_components``;
    - ``fallback`` -- exact factorization callable (default ``None``), used
      for normalization and restriction lifts. Use the same explicitly
      selected callable as for valuation extension when needed.

    OUTPUT: an object retaining the original extension, a native residue
    function field, inverse coordinate maps, reduction and lifting.
    For a cover the target is `F_Y`, with the original constant field;
    for constant base change it is `FM`. Restriction embeddings
    from recorded characteristic-zero fields
    are available through :meth:`residue_embedding`. Full constants,
    their compatible embeddings and a model over them with its genus
    are constructed on request, preserving the original residue data.
    Frobenius queries count fixed geometric components and projective
    rational points over finite extensions of the arithmetic base.

    ALGORITHM: apply :func:`residue_function_field` to the extension's
    native residue parent. Transport its reduction and lift through
    the resulting isomorphisms. The normalization does not strengthen
    any inherited candidate fixed-field identification.

    EXAMPLES: the module example computes a component whose constants
    properly contain the residue field of the ground field.
    """

    def __init__(self, extension, *, fallback=None):
        if not isinstance(extension, ComponentValuationExtension):
            raise TypeError('expected a ComponentValuationExtension')
        self._extension = extension
        self._repair = MacLaneFactorization(fallback=fallback)
        self._field, self._to, self._from = residue_function_field(
            extension.residue_field(), fallback=fallback)
        self._restrictions = {}

    def valuation_extension(self):
        """Return the identical valuation extension with its field-model status."""
        return self._extension

    def function_field(self):
        """Return the native residue function field with finite constant base."""
        return self._field

    def constant_base_field(self):
        r"""Return the native model of `k_M` with its retained embedding.

        This is the arithmetic base field, not a computation of the full
        constants. It may also differ from the finite constant base used
        to present :meth:`function_field`.
        """
        return self.constant_base_field_embedding().domain()

    def constant_base_field_embedding(self):
        r"""Return the specified embedding `k_M\longrightarrow\kappa(w)`.

        INPUT: none; `M` is the constant field of the recorded compositum.

        OUTPUT: the retained Sage morphism with domain
        :meth:`constant_base_field` and codomain :meth:`function_field`.

        ALGORITHM: use :meth:`residue_embedding` for `M`, including its
        actual finite generator. The inverse coordinate maps for `k_M`
        remain available through ``isomorphisms(M)``.

        EXAMPLES::

            sage: from wd_representations_of_curves.reduction import (
            ....:     base_change_components)
            sage: X.<x> = FunctionField(QQ)
            sage: R.<y> = X[]
            sage: F = X.extension(y^2-2-5*x, 'y')
            sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5))).extension(F)
            sage: C, = base_change_components([v], QQ, QQ.valuation(5))
            sage: C.constant_base_field().cardinality()
            5
            sage: C.constant_base_field_embedding() is C.residue_embedding(QQ)
            True
        """
        M = self._extension.domain().constant_base_field()
        return self.residue_embedding(M)

    def isomorphisms(self, field=None):
        r"""Return inverse coordinate maps for a recorded residue field.

        INPUT:

        - ``field`` -- recorded source field (default ``None``, using the
          target valuation's residue field).

        OUTPUT:

        A pair of Sage maps ``(forward, inverse)``. Without ``field``, these
        identify the native residue parent with :meth:`function_field`. For
        a source field they identify its native residue with the domain of
        :meth:`residue_embedding`. Both directions retain the same choices.

        EXAMPLES: see the module example for a reduction/lift round trip.
        """
        if field is None:
            return self._to, self._from
        self.residue_embedding(field)
        return self._restrictions[field][1:]

    def field_of_constants(self):
        r"""Return the full finite constant field `k_w` of the component.

        INPUT: none.

        OUTPUT: a native finite field, with its retained embedding given
        by :meth:`field_of_constants_embedding`. It is the algebraic
        closure of `k_M` in :meth:`function_field`.

        ALGORITHM: compute the full constants using Sage's exact
        Riemann--Roch space of the zero divisor. Normalize a generic
        finite quotient if necessary, transporting the actual embedding.
        For a rational function field its constant base is already full.
        No assumption of geometric connectedness is made.

        EXAMPLES::

            sage: from wd_representations_of_curves.reduction import (
            ....:     base_change_components)
            sage: X.<x> = FunctionField(QQ)
            sage: R.<y> = X[]
            sage: F = X.extension(y^2-2-5*x, 'y')
            sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5))).extension(F)
            sage: C, = base_change_components([v], QQ, QQ.valuation(5))
            sage: C.constant_base_field().cardinality()
            5
            sage: C.field_of_constants().cardinality()
            25
            sage: C.field_of_constants_degree(), C.genus()
            (2, 0)
            sage: C.is_geometrically_connected()
            False

        MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

        Global regular functions on a smooth projective integral curve are
        precisely its full constants: a nonconstant function has a pole.
        Sage's exact constant-field computation uses the Riemann--Roch space
        `L(0)` and returns its embedding. Finite-field normalization preserves
        that embedding; the constructor does not infer fullness from a few
        residue samples.
        """
        return self._constant_field_data()[0]

    def field_of_constants_embedding(self):
        r"""Return the retained inclusion `k_w\longrightarrow\kappa(w)`.

        The source is :meth:`field_of_constants` and the target is
        :meth:`function_field`. The finite-field coordinates need not be
        canonical. Their actual images are retained, rather than chosen
        again when another query is made.
        """
        return self._constant_field_data()[1]

    def constant_base_field_inclusion(self):
        r"""Return the compatible inclusion `k_M\longrightarrow k_w`.

        INPUT: none.

        OUTPUT: the unique Sage morphism whose composite with
        :meth:`field_of_constants_embedding` is the specified
        :meth:`constant_base_field_embedding`.

        ALGORITHM: find the image of the finite base generator among
        the roots of its minimal polynomial in `k_w`, using the given
        embedding into the function field to identify that root.
        Equal cardinalities alone do not identify the maps.
        """
        return self._constant_field_data()[2]

    def field_of_constants_degree(self):
        r"""Return `[k_w:k_M]` for the specified arithmetic base inclusion.

        This is also the number of geometric connected components of
        this arithmetic component. The degree is computed from the
        domain and codomain of :meth:`constant_base_field_inclusion`.
        """
        inclusion = self.constant_base_field_inclusion()
        return ZZ(inclusion.codomain().degree() // inclusion.domain().degree())

    def is_geometrically_connected(self):
        r"""Whether the arithmetic component is geometrically connected.

        For these smooth integral curves this is equivalent to geometric
        irreducibility, and holds exactly when the constant degree is one.
        """
        return self.field_of_constants_degree() == 1

    def function_field_over_constants(self):
        r"""Return a function-field model over the full constants `k_w`.

        INPUT: none.

        OUTPUT: a rational or simple separable native function field
        whose constant base is :meth:`field_of_constants`. It describes
        the smooth projective curve over `k_w`; no projective equations
        or points are constructed. Both inverse maps to the original
        residue field are given by :meth:`isomorphisms_over_constants`.

        ALGORITHM: write `D=k'(x)[y]` and `k_w=k'(a)`. If
        `d=[k_w:k']` and `m=[D:k'(x)]/d`, the elements `a^j y^i`,
        for `j<d` and `i<m`, form a basis over `k'(x)`. Express `y^m`
        in this basis to obtain its minimal polynomial over `k_w(x)`.
        Specify both field maps using the retained constant inclusion.
        A degree-one equation gives the rational field directly.

        EXAMPLES::

            sage: from wd_representations_of_curves.reduction import (
            ....:     base_change_components)
            sage: X.<x> = FunctionField(QQ)
            sage: R.<y> = X[]
            sage: F = X.extension(y^2-2-5*x, 'y')
            sage: v = X.valuation(GaussValuation(X._ring, QQ.valuation(5))).extension(F)
            sage: C, = base_change_components([v], QQ, QQ.valuation(5))
            sage: G = C.function_field_over_constants()
            sage: G.constant_base_field() is C.field_of_constants()
            True
            sage: to_G, from_G = C.isomorphisms_over_constants()
            sage: z = C.function_field().gen()
            sage: from_G(to_G(z)) == z
            True

        ASSUMPTIONS AND PROOF STATUS:

        The full constants and their embedding come from
        :meth:`field_of_constants`. The construction and its basis argument
        are given in :func:`model_over_full_constants`.
        """
        return self._model_over_constants()[0]

    def isomorphisms_over_constants(self):
        r"""Return the maps to and from the model over the full constants.

        The order is `D\to G`, `G\to D`, where `D` is
        :meth:`function_field` and `G` is
        :meth:`function_field_over_constants`. Thus existing reduction
        and residue inclusions can be transported without changing them.
        Both compositions are checked on all field generators.
        """
        return self._model_over_constants()[1:]

    def genus(self):
        r"""Return the genus over the full constant field `k_w`.

        INPUT: none.

        OUTPUT: the nonnegative integer `g_w=\dim_{k_w}H^1(\mathcal O)`.
        The contribution to the manuscript's sum of geometric genera
        over `k_M` is ``field_of_constants_degree() * genus()``.

        ALGORITHM: apply Sage's exact function-field genus algorithm to
        :meth:`function_field_over_constants`. Calling it directly on
        the original presentation can give a wrong answer when its
        constant base is not full. Unsupported exact computations raise
        an error, without using a guessed constant field or genus.

        MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

        Genus is invariant under the function-field isomorphism over the full
        constants. The exact native genus computation is delegated to Sage;
        its input is the model constructed by :func:`model_over_full_constants`,
        under that function's documented hypotheses.
        """
        G = self.function_field_over_constants()
        try:
            genus = ZZ(G.genus())
        except NotImplementedError as error:
            raise NotImplementedError(
                f'Sage cannot compute genus over the full constants: {G}'
            ) from error
        if genus < 0:
            raise ArithmeticError('a component genus must be nonnegative')
        return genus

    def frobenius_component_count(self, a=1):
        r"""Count geometric components fixed by the `a`-th Frobenius power.

        INPUT: ``a`` -- positive exact integer, relative to the specified
        arithmetic base `k_M` (default one).

        OUTPUT: the integer `c_a`: the constant degree `d=[k_w:k_M]`
        if `d\mid a`, and zero otherwise. Arithmetic and geometric
        Frobenius have the same fixed components.

        ALGORITHM: the geometric components form a single Frobenius
        orbit of length `d`. Use the retained full-constant inclusion to
        compute that length. See the module example.
        """
        a = _positive_degree(a)
        d = self.field_of_constants_degree()
        return d if a % d == 0 else ZZ.zero()

    def number_of_rational_points(self, a=1):
        r"""Count projective rational points over `\mathbb F_{q^a}`.

        INPUT: ``a`` -- positive exact integer (default one), where
        `q=|k_M|` for :meth:`constant_base_field`.

        OUTPUT: the exact number of rational points on this smooth
        arithmetic component over the specified finite extension. This
        counts all conjugate geometric components and points at infinity,
        not just affine solutions or closed points of degree ``a``.

        ALGORITHM: let `d=[k_w:k_M]`. Return zero if `d` does not divide
        ``a``. Otherwise apply Sage's ``number_of_rational_places(a/d)``
        to :meth:`function_field_over_constants` and multiply by `d`.
        Its native L-polynomial uses finite and infinite places and
        supplies extension counts without constructing new finite fields
        or changing the retained embeddings. A rational function field
        instead gives the projective-line count `q^a+1` over `k_w`.
        Unsupported native computations raise explicitly; no backend is
        selected and no count is made on the original smaller-base model.

        EXAMPLES: the module example has extra constants and alternates
        between zero and twice the projective-line count. Positive-genus
        examples and trace comparisons are in the projective point-count tests.

        MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

        The `d` conjugate geometric components form one Frobenius cycle. A
        rational point can occur only when `d` divides ``a``. In that case the
        components have equal counts over the given finite field, giving the
        factor `d`. Sage's exact projective-place computation supplies the count
        on the model over the full constants. This is the arithmetic input of
        [BDWZ2026]_, Lemma 3.21 (``lem:weight-one2``).
        """
        a = _positive_degree(a)
        d = self.field_of_constants_degree()
        if a % d:
            return ZZ.zero()
        G = self.function_field_over_constants()
        if isinstance(G, RationalFunctionField):
            points = self.field_of_constants().cardinality()**(a // d) + 1
        else:
            try:
                points = G.number_of_rational_places(a // d)
            except (AttributeError, NotImplementedError) as error:
                raise NotImplementedError(
                    'Sage cannot count projective points over extension '
                    f'degree {a // d} of the full constants of {G}'
                ) from error
        points = ZZ(points)
        if points < 0:
            raise ArithmeticError('a projective point count must be nonnegative')
        return d * points

    def reduce(self, element):
        r"""Reduce an integral element of `FM` in the native function field.

        INPUT:

        - ``element`` -- an element of the target function field, of nonnegative
          valuation.

        OUTPUT: its residue in :meth:`function_field`.

        ALGORITHM: compose native reduction with the retained isomorphism.
        In particular this preserves reductions of functions describing
        outgoing branches, without constructing those branches.

        EXAMPLES: see ``ybar`` in the module example.
        """
        return self._to(self._extension.reduce(element))

    def lift(self, element):
        r"""Lift a residue function to the valuation ring of `FM`.

        INPUT:

        - ``element`` -- an element of the residue field returned by this
          object.

        OUTPUT: an exact integral representative reducing to that element.
        This section of reduction is not a field homomorphism.

        ALGORITHM: apply the inverse coordinate map and the extension's
        scoped native lift. See ``reduce(lift(ybar))`` in the module example.
        """
        return self._extension.lift(self._from(self._field(element)))

    def residue_embedding(self, field):
        r"""Return the residue inclusion from a recorded target subfield.

        INPUT:

        - ``field`` -- a recorded original, lower or constant
          characteristic-zero
          field whose inclusion in the target field is retained by the extension.

        OUTPUT: a Sage field morphism into :meth:`function_field`.
        Its domain is an explicit native model of the restriction's
        residue field. For ``field=M`` this gives the actual embedding
        of `k_M`, without identifying it with the full constant field.
        :meth:`isomorphisms` gives the coordinate maps for the domain.

        ALGORITHM: lift the normalized domain's generators in the
        restricted valuation, embed in the target field and reduce. Specify the
        finite constant generator as well as the transcendental and
        algebraic generators. Sage checks their defining relations.
        The verified restrictions of the extension make lift--embed--reduce
        a field inclusion, independent of the choices of lifts.
        Retain this map and its coordinate choices for later queries.

        EXAMPLES: see ``kM_map`` and ``source_map`` in the module example.

        MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

        Compatible valuation extensions send the source valuation ring and
        its maximal ideal into the target ones. Lift--embed--reduce therefore
        induces a field embedding independently of the lift. Homomorphisms
        specify every generator, including constants. Compatibility is a
        hypothesis of the retained extension record, not inferred from samples.
        """
        if field not in self._restrictions:
            w = self._extension
            v, inclusion = w.restriction(field), w.embedding(field)
            C = self._repair.run(v.residue_field)
            normalize = (normalize_residue_field if C.is_finite()
                         else residue_function_field)
            D, to_D, from_D = normalize(C, fallback=self._repair.fallback)

            def image(z):
                lift = self._repair.run(lambda: v.lift(from_D(z)))
                return self.reduce(inclusion(lift))

            embedding = _residue_hom(D, self._field, image)
            self._restrictions[field] = embedding, to_D, from_D
        return self._restrictions[field][0]

    def __repr__(self):
        """Describe the residue field without computing its full constants."""
        return f"Component residue field: {self._field}"

    # ---------------------------------------------------------------------
    # Retained constant-field data and coordinate choices
    # ---------------------------------------------------------------------

    def _constant_field_data(self):
        if not hasattr(self, '_constants'):
            D = self._field
            if isinstance(D, RationalFunctionField):
                k = D.constant_base_field()
                embedding = D.coerce_map_from(k)
            else:
                try:
                    raw, rho = D.exact_constant_field(name='c')
                except NotImplementedError as error:
                    raise NotImplementedError(
                        f'Sage cannot compute the full constants of {D}'
                    ) from error
                k, _, from_k = normalize_residue_field(
                    raw, fallback=self._repair.fallback)
                embedding = k.hom([rho(from_k(k.gen()))], D)
            inclusion = _constant_inclusion(
                self.constant_base_field(),
                self.constant_base_field_embedding(), k, embedding)
            self._constants = k, embedding, inclusion
        return self._constants

    def _model_over_constants(self):
        if not hasattr(self, '_constant_model'):
            self._constant_model = model_over_full_constants(
                self._field, self.field_of_constants(),
                self.field_of_constants_embedding())
        return self._constant_model


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _positive_degree(a):
    """Require a positive exact extension degree without rounding."""
    a = _integer(a, 'extension degree')
    if a <= 0:
        raise ValueError('extension degree must be positive')
    return a


def _constant_inclusion(k, image, l, embedding):
    """Factor a specified finite-field inclusion through the full constants."""
    roots = k.gen().minimal_polynomial().change_ring(l).roots(
        multiplicities=False)
    matches = [a for a in roots if embedding(a) == image(k.gen())]
    if len(matches) != 1:
        raise ArithmeticError('the specified constant inclusion is not unique')
    return k.hom([matches[0]], l)


def _residue_hom(C, D, image):
    """Specify all generators, including the actual finite constant embedding."""
    if isinstance(C, FiniteField):
        return C.hom([D(image(C.gen()))], D)
    B = (C.constant_base_field() if isinstance(C, RationalFunctionField)
         else C.base_field())
    base_map = _residue_hom(B, D, lambda z: image(C(z)))
    return C.hom([D(image(C.gen()))], base_morphism=base_map)
