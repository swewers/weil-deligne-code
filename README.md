# Weil–Deligne representations of curves

This SageMath package accompanies *Weil–Deligne representations of curves
via semistable reduction* by Irene Bouw, Giovanni Bruno, Stefan Wewers and
Xiaodong Zhang. It computes the Frobenius-semisimplified Weil–Deligne
representation of the first cohomology of a smooth projective curve from
supplied semistable-reduction data or an admissible cover equation.

For mathematical definitions, conventions and algorithms, see the
[documentation](#documentation-and-tests) and the accompanying article.

## License

This software is distributed under the GNU General Public License,
version 2 or (at your option) any later version (`GPL-2.0-or-later`),
without any warranty. See [LICENSE](LICENSE) for the full license text.

## Installation

From the repository root, install into SageMath's Python environment:

```sh
sage -pip install -e .
```

For notebooks and documentation tools, install the optional dependencies:

```sh
sage -pip install -e '.[notebooks,docs]'
```

The article is maintained separately; its source is not needed to install
or run this package. See the documentation's bibliography for the
accompanying manuscript and mathematical sources.

## Requirements and scope

SageMath (tested with 10.8) implements the mathematical algorithms,
valuations, residue fields and Weil–Deligne representations. Residual
polynomial factorization tries Sage's native routines first; Magma or
Oscar/Hecke can be explicitly selected as a `fallback` when needed.
The **local Galois oracle requires Magma** (tested with 2.29-3),
including in complete curve computations that select Oscar for factorization.
Importing the package starts neither Magma nor Julia. There is no MCLF
runtime dependency. The documentation uses Sphinx 7–9
with the Read the Docs theme; install these with `sage -pip install -e '.[docs]'`
from the repository root.

The optional Oscar backend uses **Hecke.jl and JSON3.jl** for residual
factorization, including nonrational coefficient fields; a full Oscar.jl
installation is not required. Tested versions are Julia 1.10.13, Hecke 0.41.1
and JSON3 1.14.3. With Julia 1.10 or later, create a dedicated environment:

```sh
julia --project="$HOME/.local/share/wd-oscar" -e '
using Pkg
Pkg.add([PackageSpec(name="Hecke", version="0.41.1"),
         PackageSpec(name="JSON3", version="1.14.3")])
Pkg.pin(["Hecke", "JSON3"])
'
```

`WD_OSCAR_JULIA` selects a Julia executable (default `julia` on `PATH`);
`WD_OSCAR_PROJECT` selects its environment (default
`~/.local/share/wd-oscar`). Retain its `Project.toml` and `Manifest.toml`
with the Julia version to reproduce the resolved dependencies using
`Pkg.instantiate()`. Factorization calls do not install packages.
The subprocess implementation has been tested on Linux; Windows portability
has not been established. See the backend's API documentation for exact
field normalization, checks and remaining upstream limitations.

The coordinator requires the curve function field, component valuations,
outgoing branches and a resolving extension; it does not find or certify a
semistable model from an arbitrary equation. The automatic admissible-cover
path constructs that input by separating a branch-superset marking, checking
the actual residue inclusions, and constructing a local splitting field
followed by tame resolution. Its general criterion and marking-model
algorithm have unresolved proof obligations documented in their public
docstrings.

Throughout the package, local fields have characteristic zero and are
represented by exact number fields with a unique place above the chosen
prime $p$, with valuations normalized by $v(p)=1$. `LocalFieldModel`
retains an exact field and its valuation; its degree and ramification
invariants are absolute. Constant extensions require compatible embeddings
of the exact fields supported by Sage coercion. The supplied `LocalGaloisData`
oracle and its backend support only ground field $\mathbb{Q}_p$.

`ModelOfProjectiveLine` accepts valuations on one function field `K(x)`,
with finite inductive presentations and a least element as root, including
uniformizer-power coordinate scalings. It checks centered
potential semistability by adding infima and geometric component-splitting
jumps, computed from translated key-polynomial Newton polygons over the
original base. It reports missing vertices without changing the input and
computes the outgoing closed points of a verified rooted model. No extension
field or Magma is needed. The cover adapter takes this model instead of
separate component and branch lists; branch-locus separation and
phi-semistability over the supplied resolving field remain conditional.

For automatic tame-superelliptic input over `QQ`, use the base valuation,
the exact polynomial (including its multiplier and repeated factors), and
the exponent in this order:

```python
from sage.all import QQ, PolynomialRing
from wd_representations_of_curves.automatic_covers import (
    weil_deligne_from_superelliptic,
)
x = PolynomialRing(QQ, 'x').gen()
WD, metadata = weil_deligne_from_superelliptic(
    QQ.valuation(5), x*(x-1), 2, verification='full')
```

`weil_deligne_from_admissible_cover(v_K, equation, ...)` uses the same path
for equations in `K(x)[y]`. The preparation functions in
`admissible_reduction` need no Galois oracle;
`prepare_resolved_admissible_cover` additionally constructs and checks the
resolving extension without running WD reconstruction. Intermediate
geometry and field provenance are retained in `metadata['automatic']`.
Inseparable residue inclusions are rejected. A separate interface accepts
supplied degree-p cover data.
If exact auxiliary-field lifting rejects the default arithmetic precision,
rerun with a larger `precision` (the automatic literature tests use 240).
The splitting and resolving fields remain fully certified; explicit
`verification='candidate'` affects only the coordinator's auxiliary queries.

Exact arithmetic over an auxiliary field does not certify its identification
with a prescribed fixed field. Full verification uses uniqueness for
unramified queries and exact Hensel certificates for ramified queries,
including wild extensions. The latter verify the original labelled root
action and the prescribed subgroup in an unramified/Eisenstein presentation.
Insufficient accuracy or an unsupported presentation raises an error.
Explicit `verification='candidate'` skips this certificate; the returned
metadata preserves the distinction. Conductors of formal
representations are exact when the necessary ramification filtration is known;
a missing wild contribution raises an error. Invariants of a curve remain
conditional when its field identification or geometric input is conditional.
See the module docstrings for precise supported presentations and limitations.

## Basic usage

For interactive use, start with the [notebook setup guide](notebooks/README.md)
and [installation-check notebook](notebooks/00_setup.ipynb). The notebooks
are included in this repository. From the repository root, install with
`sage -pip install -e '.[notebooks]'` and launch
`sage -n jupyterlab`. Select the **SageMath** kernel. Source notebooks are
kept without outputs; executed copies and exports belong in the ignored
`notebooks/_output/` directory.
The [Section 5.1 notebook](notebooks/01_section_5_1.ipynb) computes the
superelliptic example from the article and explains its character
decomposition, auxiliary fields and comparison with the hand calculation.

Work from the repository root, or install into Sage's Python environment.
The good-reduction curve `y^2 = x^3 + 3*x + 2` over $\mathbb{Q}_5$ has one Gauss
component and no outgoing branches:

```python
from sage.all import FunctionField, GaussValuation, PolynomialRing, QQ
from wd_representations_of_curves.compute import weil_deligne_representation
from wd_representations_of_curves.galois_data import LocalGaloisData

X = FunctionField(QQ, 'x')
x = X.gen()
y = PolynomialRing(X, 'y').gen()
F = X.extension(y*y - x**3 - 3*x - 2, 'y')
vK = QQ.valuation(5)
v = X.valuation(GaussValuation(X._ring, vK)).extension(F)
T = PolynomialRing(QQ, 'T').gen()
oracle = LocalGaloisData(5, T)  # explicitly uses Magma; L = K
WD, metadata = weil_deligne_representation(
    (QQ, vK), F, [v], [], oracle,
    invariant_orientation=True, verification='full')
assert WD.local_euler_polynomial() == 1 - T + 5*T*T
assert WD.conductor_exponent() == WD.swan_conductor() == 0
```

For the same curve, the optional cover adapter computes the component and
branch data from the rooted target model:

```python
from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine)
from wd_representations_of_curves.covers import (
    weil_deligne_representation_of_cover)

model = ModelOfProjectiveLine([X.valuation(GaussValuation(X._ring, vK))])
assert model.check()['centered']
assert model.outgoing_branches() == ()
WD, metadata = weil_deligne_representation_of_cover(
    (QQ, vK), F.coerce_map_from(X), model, oracle,
    cover_hypothesis='degree_at_most_p', geometry='branch_separating',
    separates_branch_locus=True)
```

For a model whose normalization and outgoing branches are supplied as
geometric hypotheses, use `geometry='supplied'`; branch separation may then
be `False` or `None`. Arithmetic verification and the check
`WD.dimension() == 2*F.genus()` do not certify those geometric hypotheses.

The scripts in [`examples/`](examples/) give complete good, multiplicative
and wild elliptic computations, finite-cover examples, and the genus-four
superelliptic example from Section 5.1 of the article. They include independent
checks and retain the verification status of the result.

For progress and query timings, enable Python logging before computing:
`logging.basicConfig(level=logging.INFO)` (after `import logging`).
The weight-zero routine reuses traces in the finite quotient determined
by the component and branch degrees over the resolving field. The expensive
genus-14 example from Schwegele's report is in
[`examples/schwegele.py`](examples/schwegele.py).

Their computation functions accept an optional factorization `fallback`.
See the [Oscar backend module](wd_representations_of_curves/backends/oscar.py)
for examples of selecting Hecke and collecting diagnostics. Sage is tried
first. Exact transport and product checks do not independently prove
irreducibility; that relies on Hecke's factorization algorithm.

## Documentation and tests

Mathematical explanations and API documentation live in the Python docstrings.
To build the HTML documentation, run `make -C docs check` from the
repository root, then open `docs/_build/html/index.html` in a browser.
The documentation follows the package modules and includes a bibliography.

Documentation and test commands, run from the repository root:

```sh
make -C docs check
sage -python -m pytest -q -rs -p no:cacheprovider
sage -python -m pytest -q -rs -p no:cacheprovider -m slow
PYTHONPATH=. sage -t --optional=sage,magma wd_representations_of_curves examples
PYTHONPATH=. sage -t --long --optional=sage,magma wd_representations_of_curves examples
```

Ordinary pytest excludes all `slow` regressions, including the approximately
45-minute genus-14 computation. Run that case explicitly with:

```sh
sage -python -m pytest -q -m slow tests/test_schwegele.py --log-cli-level=INFO
```

Magma tests skip when Magma is unavailable; `-rs` shows the reasons.
With the Julia environment above configured (set `WD_OSCAR_JULIA` and
`WD_OSCAR_PROJECT` if needed), run
the Oscar pytest suite and explicitly enable Sage's optional `oscar` tag:

```sh
sage -python -m pytest -q -rs -p no:cacheprovider tests/test_oscar_factorization.py
PYTHONPATH=. sage -t --optional=sage,oscar wd_representations_of_curves/backends/oscar.py
```

All Oscar pytest cases should execute with that installation. Arithmetic
cases skip if Julia or the project is missing; inspect the skip summary.
The explicitly enabled Oscar doctests fail if the backend cannot run.
For a combined doctest run, use `--long --optional=sage,magma,oscar`.
Ordinary doctests omit examples marked
`# long time`; `--long` includes them. An HTML build does not execute tests.
Generated documentation under `docs/_build/` is not versioned.
