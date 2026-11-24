r"""Exact arithmetic data for component and branch tests.

The quadratic covers have squarefree nonconstant right-hand sides, so
regularity follows from a simple geometric branch point. Split reductions
are distinguished by the displayed probes. Constant fields have a unique
place above the chosen prime.
The longer chains test ramification, nested constants and inseparability;
the supplied marked points need not be nodes of a semistable model.
"""

from sage.all import FunctionField, GaussValuation, NumberField, PolynomialRing, QQ
from wd_representations_of_curves.residual_factorization import (
    MacLaneFactorization, _generators,
)



SMALL_FIXTURES = (
    'good_trivial', 'good_unramified', 'good_ramified', 'scaled_disc',
    'constants_trivial', 'constants_split', 'split_unramified',
    'split_trivial', 'wild_disc',
)


EXTENSION_FIXTURES = SMALL_FIXTURES + (
    'long_constant', 'upper_ramified', 'upper_obstruction',
)


CONSTANT_FIXTURES = EXTENSION_FIXTURES + (
    'constants_cubic', 'positive_constants', 'positive_split',
    'positive_cubic', 'genus_two',
)


BRANCH_FIXTURES = (
    'rational_split', 'rational_nonsplit', 'rational_infinity',
    'elliptic_split', 'elliptic_selected', 'elliptic_infinity',
    'constants_split', 'positive_split', 'ramified_split', 'ramified_single',
    'inseparable', 'inseparable_nonrational', 'inseparable_infinity',
)


# -----------------------------------------------------------------------------
# Arithmetic fixtures
# -----------------------------------------------------------------------------


def valuation_fixture(name):
    r"""Construct one exact quadratic-cover fixture.

    INPUT: ``name`` -- a member of ``SMALL_FIXTURES``.

    OUTPUT: a dictionary retaining fields, valuations, generator probes,
    the integral scaling, and independently predicted relative e/f.

    ALGORITHM: use squarefree, nonconstant `h(x)` and `f=y^2-h(x)`.
    A simple zero of `h` proves geometric irreducibility, independently
    of Sage's factorization. Extend the Gauss valuation, or its disc
    augmentation `v(x)=1`, and choose the component/place by the probes
    given below.

    """
    if name not in SMALL_FIXTURES:
        raise ValueError('unknown fixture: ' + str(name))
    X = FunctionField(QQ, 'x')
    x = X.gen()
    R = PolynomialRing(X, 'y')
    y = R.gen()
    p, depth, scale = ((2, 1, QQ.one()) if name == 'wild_disc'
                       else (5, 0, QQ.one()))
    if name == 'scaled_disc':
        depth, scale = 1, QQ(5)
        h = x**3 / 3125 + x / 125 + QQ(1) / 25
    elif name.startswith('constants'):
        h = 2 + 5*x
    elif name in ('split_unramified', 'split_trivial'):
        h = x*x + 5
    elif name == 'wild_disc':
        h = x**3 + 1
    else:
        h = x**3 + x + 1
    f = y*y - h
    _check_cover(f)
    F = X.extension(f, 'y')
    vK = QQ.valuation(p)
    inductive = GaussValuation(X._ring, vK)
    if depth:
        inductive = inductive.augmentation(X._ring.gen(), depth)
    vX = X.valuation(inductive)
    source = vX.extensions(F)
    probes = []
    if name in ('split_unramified', 'split_trivial'):
        probes = [F.gen() - F(x)]
    elif name == 'wild_disc':
        probes = [F.gen() - 1]
    signatures = [tuple(v(z) for z in probes) for v in source]
    assert len(set(signatures)) == len(source)
    vY = source[signatures.index(max(signatures))]
    if name.endswith('trivial'):
        M, vM, places, place_probes = QQ, vK, [vK], []
    else:
        c = p if name in ('good_ramified', 'scaled_disc', 'wild_disc') else 2
        Q = PolynomialRing(QQ, 'a')
        M = NumberField(Q.gen()**2 - c, 'a')
        places = vK.extensions(M)
        place_probes = [M.gen() - 1] if len(places) > 1 else []
        signatures = [tuple(v(z) for z in place_probes) for v in places]
        assert len(set(signatures)) == len(places)
        vM = places[signatures.index(max(signatures))]
    expected = [(1, 1)]
    if name in ('good_unramified', 'split_unramified'):
        expected = [(1, 2)]
    elif name in ('good_ramified', 'scaled_disc', 'wild_disc'):
        expected = [(2, 1)]
    elif name == 'constants_split':
        expected = [(1, 1), (1, 1)]
    return dict(name=name, p=p, depth=depth, scale=scale, X=X, F=F, M=M,
                vK=vK, vX=vX, vY=vY, vM=vM, source=source, places=places,
                source_residue=vY.residue_field(), kM=vM.residue_field(),
                component_probes=probes, place_probes=place_probes,
                expected=expected)


def extension_fixture(name, fallback=None):
    r"""Return exact fields, a component valuation and predicted relative indices.

    INPUT: a fixture name; optional explicit residual-factorization callable.

    OUTPUT: a dictionary with `F,M,v_Y,v_M`, rational lower field and
    valuation, complete source fibre, and the expected relative `e,f`.

    ALGORITHM: reuse the displayed equations, computing the original
    valuation natively with the exact factorization fallback where needed. The source
    valuation is supplied to the production operation, not chosen by it.
    """
    if name in SMALL_FIXTURES:
        return valuation_fixture(name)
    if name not in EXTENSION_FIXTURES + ('nonrational',):
        raise ValueError('unknown fixture: ' + str(name))
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    a = PolynomialRing(QQ, 'a').gen()
    p = 3 if name == 'nonrational' else 2
    if name == 'long_constant':
        s = _residual_keys(a)[2]
        g, f = s*s-2**17, y*y-y-2*x
        expected = [(2, 8)]
    elif name == 'upper_ramified':
        q = y*y-2
        r = q*q-8*y
        g, f = a*a+a+1, r*r-256*q-2**20*x
        expected = [(1, 2)]
    elif name == 'upper_obstruction':
        s = _residual_keys(y)[2]
        g, f = a*a-2, s*s-2**17*x
        expected = [(1, 2)]
    else:
        q = y*y-(x**3-x)
        g, f = a*a-2, q*q+3*q+9*x
        expected = [(1, 2)]
    assert f.is_irreducible()
    F, M = X.extension(f, 'y'), NumberField(g, 'a')
    vK = QQ.valuation(p)
    vX = X.valuation(GaussValuation(X._ring, vK))
    source = MacLaneFactorization(fallback=fallback).run(lambda: vX.extensions(F))
    return dict(name=name, X=X, F=F, M=M, vK=vK, vX=vX, vY=source[0],
                vM=vK.extension(M), source=source, expected=expected)


def constant_fixture(name, fallback=None, shift=0):
    r"""Supply component valuations and independent constant/genus predictions.

    INPUT: fixture name, optional exact factorization callable, and an
    integral shift of `y` by ``shift*x`` in the positive-genus example.

    OUTPUT: field data and the expected list of pairs
    ``(constant_degree, genus_over_full_constants)``.

    ALGORITHM: reuse the component fixtures or lift the displayed smooth
    hyperelliptic equations to characteristic zero. A nonzero shift
    changes only coordinates. For the cubic unramified query use the
    irreducible polynomial `a^3+a+1` modulo 5.
    """
    if name in EXTENSION_FIXTURES + ('nonrational', 'constants_cubic'):
        source = 'constants_trivial' if name == 'constants_cubic' else name
        d = extension_fixture(source, fallback)
        if name == 'constants_cubic':
            a = PolynomialRing(QQ, 'a').gen()
            M = NumberField(a**3+a+1, 'a')
            d.update(name=name, M=M, vM=M.valuation(5))
        genus = 1 if name in ('good_trivial', 'good_unramified',
                              'good_ramified', 'scaled_disc', 'nonrational') else 0
        degree = (8 if name == 'upper_obstruction' else
                  2 if name in ('constants_trivial', 'constants_cubic') else 1)
        count = 2 if name == 'constants_split' else 1
        return d, [(degree, genus)]*count
    if name not in CONSTANT_FIXTURES:
        raise ValueError('unknown fixture: ' + str(name))
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    a = PolynomialRing(QQ, 'a').gen()
    if name == 'genus_two':
        f = y*y-x**5-x-1
    else:
        f = ((y+shift*x)**2-x**3-x)**2-2-5*x
        assert (((a*a-2)/5)**3+(a*a-2)/5+a).is_squarefree()
    assert f.is_irreducible()
    F = X.extension(f, 'y')
    vX = X.valuation(GaussValuation(X._ring, QQ.valuation(5)))
    v = vX.extension(F)
    if name == 'positive_split':
        M = NumberField(a*a-2, 'a')
        expected = [(1, 1), (1, 1)]
    elif name == 'positive_cubic':
        M = NumberField(a**3+a+1, 'a')
        expected = [(2, 1)]
    else:
        M = QQ
        expected = [(1, 2)] if name == 'genus_two' else [(2, 1)]
    d = dict(name=name, F=F, X=X, vY=v, vX=vX, M=M, vM=M.valuation(5),
             curve_y=F.gen()+shift*F(x))
    return d, expected


def point_fixture(name, fallback=None):
    r"""Return exact arithmetic component data and requested extension degrees.

    INPUT: a fixture name and optional exact factorization callable.

    OUTPUT: field data and a tuple of positive powers.

    ALGORITHM: reuse constant/genus fixtures. Add the elliptic equation
    `y^2=x^3+3x+2` at 5, and the genus-two equation
    `y^2=2(x^3-x)^2+2` at 3. The latter is smooth, has no affine
    `F_3`-points, and its nonsquare leading coefficient also excludes
    rational points at infinity. Its characteristic-zero function field
    is regular because the degree-six polynomial is squarefree.
    """
    if name in ('good_elliptic', 'pointless'):
        X = FunctionField(QQ, 'x')
        x = X.gen()
        y = PolynomialRing(X, 'y').gen()
        p = 5 if name == 'good_elliptic' else 3
        h = x**3+3*x+2 if p == 5 else 2*(x**3-x)**2+2
        F = X.extension(y*y-h, 'y')
        vX = X.valuation(GaussValuation(X._ring, QQ.valuation(p)))
        d = dict(name=name, X=X, F=F, vY=vX.extension(F),
                 M=QQ, vM=QQ.valuation(p))
    else:
        d, _ = constant_fixture(name, fallback)
    powers = (1, 2, 7, 8, 16) if name == 'upper_obstruction' else (1, 2, 3, 4)
    return d, powers


def branch_fixture(name, fallback=None):
    r"""Return exact component data, one supplied branch and expected degrees.

    INPUT: fixture name and optional exact factorization callable.

    OUTPUT: ``(data, (v, bar_v), degrees)``. The last entry predicts
    the residue degrees of the lifted arithmetic points over `k_M`.

    ALGORITHM: construct the rational-disc or elliptic/constant
    fixture, and specify one source point over a rational place. The
    branch is input to the lifting service, not inferred from a model.
    The split quadratic point has two residue-degree-one lifts.
    """
    if name not in BRANCH_FIXTURES + ('nonrational',):
        raise ValueError('unknown branch fixture: ' + str(name))
    if name.startswith(('rational', 'ramified', 'inseparable')):
        p = 2 if name.startswith('inseparable') else 5
        F = FunctionField(QQ, 'x')
        a = PolynomialRing(QQ, 'a').gen()
        v = GaussValuation(F._ring, QQ.valuation(p))
        if name.startswith('rational'):
            M = NumberField(a*a-2, 'a')
        else:
            v = v.augmentation(F._ring.gen(), QQ(1)/2)
            M = NumberField(a*a-p, 'a')
        d = dict(F=F, vY=F.valuation(v), M=M, vM=M.valuation(p))
    elif name == 'positive_split':
        d, _ = constant_fixture(name)
    else:
        previous = ('good_unramified' if name.startswith('elliptic')
                    else name)
        d = extension_fixture(previous, fallback)
    D = MacLaneFactorization(fallback=fallback).run(d['vY'].residue_field)
    B = D.rational_function_field()
    t = B.gen()
    if name.endswith('infinity'):
        prime = 1/t
    elif name == 'rational_split':
        prime = t*t-2
    elif name == 'rational_nonsplit':
        prime = t**3+t+1
    elif name == 'inseparable_nonrational':
        prime = t*t+t+1
    elif name in ('elliptic_split', 'ramified_split'):
        prime = t-1
    else:
        prime = t
    bar_v = MacLaneFactorization(fallback=fallback).run(
        lambda: B.valuation(prime).extensions(D))[0]
    expected = [1]
    if name in ('rational_split', 'elliptic_split', 'constants_split',
                'ramified_split'):
        expected = [1, 1]
    elif name == 'rational_nonsplit':
        expected = [3]
    elif name == 'inseparable_nonrational':
        expected = [2]
    elif name == 'positive_split':
        expected = [2, 2]
    return d, (d['vY'], bar_v), expected


# -----------------------------------------------------------------------------
# Exact map checks and helpers
# -----------------------------------------------------------------------------


def check_residue_maps(data, C, fallback=None):
    r"""Check inverse maps and commuting reductions on exact fixture elements.

    INPUT: fixture data, a ``ComponentResidueField``, optional factorization.

    OUTPUT: ``None``; failed identities raise an assertion error.

    ALGORITHM: test all tower generators and rational expressions in them,
    then compare lift--embed--reduce with the induced field morphisms.
    Also reduce the original `x,y` when integral, and scaled generators
    and units. This checks implementation consistency, not completeness
    of the valuation extension enumeration.
    """
    w, D = C.valuation_extension(), C.function_field()
    to_D, from_D = C.isomorphisms()
    for z in _generators(w.residue_field()):
        assert from_D(to_D(z)) == z
    for z in _generators(D):
        assert to_D(from_D(z)) == z
        assert C.reduce(C.lift(z)) == z
        if z != -1:
            h = (z*z+z+1)/(z+1)
            assert C.reduce(C.lift(h)) == h
    repair = MacLaneFactorization(fallback=fallback)
    for B in (data['F'], data['M'], data['X'], w.domain().base_field()):
        v = w.restriction(B)
        embedding = C.residue_embedding(B)
        forward, inverse = C.isomorphisms(B)
        raw = repair.run(v.residue_field)
        for z in _generators(raw):
            assert inverse(forward(z)) == z
            lift = repair.run(lambda: v.lift(z))
            assert embedding(forward(z)) == C.reduce(w.embedding(B)(lift))
        for z in _generators(embedding.domain()):
            assert forward(inverse(z)) == z
        b = B.gen()
        p = B(raw.characteristic())
        for h in (b, b+1, p*b, p, B.zero()):
            if repair.run(lambda: v(h)) >= 0:
                red = repair.run(lambda: v.reduce(h))
                assert embedding(forward(red)) == C.reduce(w.embedding(B)(h))


def check_constant_maps(C):
    r"""Check retained constant inclusions and inverse function-field maps.

    INPUT: a component returned by the component service.

    OUTPUT: ``None``; exact disagreements raise an assertion error.

    ALGORITHM: check the arithmetic base diagram, the full constant
    generator, all function-field generators and a rational expression
    in each. Also transport reduction/lift without replacing the
    component's original residue model or extension object.
    """
    k, rho = C.field_of_constants(), C.field_of_constants_embedding()
    inclusion = C.constant_base_field_inclusion()
    b = C.constant_base_field().gen()
    assert rho(inclusion(b)) == C.constant_base_field_embedding()(b)
    assert (k.cardinality() == C.constant_base_field().cardinality()
            ** C.field_of_constants_degree())
    G = C.function_field_over_constants()
    to_G, from_G = C.isomorphisms_over_constants()
    assert G.constant_base_field() is k
    assert from_G(G(k.gen())) == rho(k.gen())
    for z in _generators(C.function_field()):
        assert from_G(to_G(z)) == z
        if z != -1:
            h = (z*z+z+1)/(z+1)
            assert from_G(to_G(h)) == h
        assert to_G(C.reduce(C.lift(z))) == to_G(z)
    for z in _generators(G):
        assert to_G(from_G(z)) == z
    assert C.is_geometrically_connected() == (C.field_of_constants_degree() == 1)


def _check_cover(f):
    """Prove regularity for the supported squarefree quadratic fixtures."""
    if f.degree() != 2 or f[2] != 1 or f[1] != 0:
        raise ValueError('fixture requires y^2-h(x) in characteristic zero')
    h = -f[0]
    if h.parent().characteristic() != 0 or h.denominator().degree() != 0:
        raise ValueError('fixture requires a polynomial h in characteristic zero')
    h = h.numerator()
    if h.degree() < 1 or h.gcd(h.derivative()).degree() != 0:
        raise ValueError('fixture requires nonconstant squarefree h')


def _residual_keys(t):
    q = t*t + t + 1
    r = q*q + 2*q + 4*t
    s = r*r + 8*r + 32*t*q
    return q, r, s
