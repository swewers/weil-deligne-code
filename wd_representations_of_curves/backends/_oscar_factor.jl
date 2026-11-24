"""
Exact factors over finite fields and function fields.

The input field is a finite field, k(t), or a simple separable extension
of k(t) over its full finite constants, prepared by the public Sage
backend. Specified defining equations and generator coordinates identify
the coefficient field. Hecke supplies irreducible factors, units and
multiplicities; Sage independently checks coordinate transport and products.
No local-field computations or finite-precision arithmetic occur here.

This private worker reads JSON lines and writes one response for each line.
Integer coordinates are strings, avoiding machine-integer rounding.
"""
module ResidualFactors

using Hecke
using JSON3

# -----------------------------------------------------------------------------
# Factorization
# -----------------------------------------------------------------------------

"""
Factor a nonzero polynomial in the field specified by request["field"].

INPUT: defining field equations, coefficient arrays, and round-trip samples.
OUTPUT: exact factor/unit arrays, samples and dependency versions.
ASSUMPTIONS: the equations define the field and its full constant field.
ALGORITHM: reconstruct those equations and call Hecke.factor. If its bounded
shift search fails over an algebraic field k(t)(a), try f(z+t*a) once and
transport the factors back by z -> z-t*a. This invertible translation
preserves irreducibility and multiplicities. Exhaustion still raises.
PROOF STATUS: irreducibility relies on Hecke's exact factorization contract;
the calling Sage function documents and checks the coordinate isomorphisms.
"""
function factor_request(request)
    codec = field_codec(request["field"])
    R, z = polynomial_ring(codec.field, "z")
    f = R([decode(codec, c) for c in request["coefficients"]])
    shift = zero(codec.field)
    fac = try
        factor(f)
    catch err
        if codec.kind != "algebraic" ||
           !(err isa ErrorException && sprint(showerror, err) == "not plausible")
            rethrow()
        end
        shift = codec.field(gen(base_field(codec.field))) * gen(codec.field)
        factor(f(z+shift))
    end
    @assert evaluate(fac) == f(z+shift)
    u = R(unit(fac))
    factors = []
    for (g, e) in fac
        # Rational-function factorization may clear denominators in factors.
        # Move every leading coefficient into the unit before exporting.
        c = leading_coefficient(g)
        h = divexact(g, c)(z-shift)
        u *= c^e
        push!(factors, Dict(
            "coefficients" => [encode(codec, coeff(h, i))
                               for i in 0:degree(h)],
            "exponent" => e))
    end
    @assert degree(u) == 0
    return Dict("status" => "ok", "factors" => factors,
                "translation_used" => !iszero(shift),
                "unit" => encode(codec, coeff(u, 0)),
                "samples" => [encode(codec, decode(codec, c))
                              for c in request["samples"]])
end

# Hecke 0.41.1 otherwise computes this norm through Newton power sums,
# which can divide by the characteristic. The more specific method below
# is confined to this worker; no installed dependency source is patched.
"""
    Hecke.norm(f::Generic.Poly{<:Generic.AbsSimpleFunctionFieldElem})

Return N_{L/K}(f) in K[z] for L = K(a), using the specified power basis.
INPUT: a polynomial f over a simple function field L with base field K.
OUTPUT: the determinant of multiplication by f on K[z] tensor_K L.
ALGORITHM: column j contains the a-coordinates of f*a^j. Take the exact
determinant over K[z]. This works in every characteristic and uses no
division by integers arising from Newton identities.
MATHEMATICAL JUSTIFICATION AND PROOF STATUS: the field norm is defined by
this multiplication determinant; scalar extension from K to K(z) gives
the polynomial norm. The power basis follows from L's defining equation.
"""
function Hecke.norm(f::Generic.Poly{<:Generic.AbsSimpleFunctionFieldElem})
    L = base_ring(f)
    K = base_field(L)
    R, z = polynomial_ring(K, "z")
    n = degree(L)
    M = zero_matrix(R, n, n)
    for j in 0:n-1, i in 0:degree(f)
        c = coeff(f, i)*gen(L)^j
        for r in 0:n-1
            M[r+1, j+1] += R(coeff(c, r))*z^i
        end
    end
    return det(M)
end

# -----------------------------------------------------------------------------
# Coordinate transport
# -----------------------------------------------------------------------------

function field_codec(description)
    kind = description["kind"]
    if kind == "prime"
        k = GF(ZZ(parse(BigInt, description["p"])))
        return (kind=kind, field=k, base=nothing)
    end
    base = field_codec(description["base"])
    if kind == "rational"
        K, t = rational_function_field(base.field, "t")
    else
        R, b = polynomial_ring(base.field, "b")
        f = R([decode(base, c) for c in description["modulus"]])
        if kind == "finite"
            K, a = finite_field(f, "c")
        elseif kind == "algebraic"
            K, a = function_field(f, "a")
        else
            error("unsupported coefficient field kind: $kind")
        end
    end
    return (kind=kind, field=K, base=base)
end

function decode(codec, coordinates)
    K = codec.field
    if codec.kind == "prime"
        return K(parse(BigInt, coordinates))
    elseif codec.kind == "rational"
        return evaluate_coordinates(codec, coordinates[1]) //
               evaluate_coordinates(codec, coordinates[2])
    end
    return evaluate_coordinates(codec, coordinates)
end

function evaluate_coordinates(codec, coordinates)
    K = codec.field
    a = gen(K)
    z = zero(K)
    for c in reverse(coordinates)
        z = z*a + K(decode(codec.base, c))
    end
    return z
end

function encode(codec, z)
    K = codec.field
    if codec.kind == "prime"
        return string(lift(ZZ, z))
    elseif codec.kind == "rational"
        return [[encode(codec.base, c) for c in coefficients(p)]
                for p in (numerator(z), denominator(z))]
    end
    return [encode(codec.base, coeff(z, i)) for i in 0:degree(K)-1]
end

end # module

for line in eachline(stdin)
    reply = try
        ResidualFactors.factor_request(ResidualFactors.JSON3.read(line))
    catch err
        Dict{String,Any}(
            "status" => (err isa MethodError ? "unsupported" : "error"),
            "error" => sprint(showerror, err))
    end
    reply["versions"] = Dict(
        "julia_version" => string(VERSION),
        "hecke_version" => string(pkgversion(ResidualFactors.Hecke)),
        "json3_version" => string(pkgversion(ResidualFactors.JSON3)))
    println(ResidualFactors.JSON3.write(reply))
    flush(stdout)
end
