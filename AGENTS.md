# Instructions for Codex: wd_representations_of_curves

These instructions apply to this entire standalone software repository.
Paths below are relative to the repository root unless stated otherwise.
The accompanying article is maintained in a separate repository. Work only
on the requested software task; do not modify the article repository or
unrelated files unless the user explicitly requests it.

## Source of truth and scope

- Follow the current user request. Before implementing nontrivial
  mathematics, inspect the relevant statements in the accompanying article,
  especially Sections 2 and 3. Consult a local article checkout when
  available (sources `Paper/2-stable_reduction.tex` and
  `Paper/3-computing_WD-reps.tex` within that checkout), or the manuscript
  reference in `docs/references.rst`. Do not assume a fixed relative path
  to the article repository. If the needed manuscript is unavailable,
  report this explicitly and request the relevant source before making
  mathematical changes that depend on it.
- Mathematical design decisions belong to Stefan Wewers and the planning
  conversation. Do not invent a theorem, fill an unresolved mathematical gap,
  or silently change hypotheses. Report unresolved mathematical questions
  explicitly.
- The code is **stand-alone SageMath** and must **not import MCLF**.
  It should be easy to migrate its reduction functionality to MCLF later.
- Keep a clear boundary between public Sage data/interfaces and the Magma
  implementation. Magma calls belong only in `backends/magma.py` and its
  private helpers. Oscar/Hecke is an additional optional residual-factorization
  backend, isolated in `backends/oscar.py` and its private Julia helper;
  the local Galois oracle still requires Magma. Never make either backend
  a package-import requirement or start an external process on import.
- The package name is `wd_representations_of_curves`, directly under
  the repository root (no `src/` folder).

## MCLF conventions, mathematical style and documentation

This project is stand-alone, but **all applicable mathematical conventions,
nomenclature, Sage interfaces and coding style must agree with MCLF**. Before
implementing a relevant module, inspect the corresponding MCLF source and
documentation, preferably a local checkout of
`https://github.com/MCLF/mclf`. Useful reference modules include
`mclf/curves/smooth_projective_curves.py`,
`mclf/semistable_reduction/reduction_trees.py`,
`mclf/semistable_reduction/semistable_models.py`, and
`mclf/padic_extensions/fake_padic_extensions.py`.
Use MCLF's treatment of curves by function fields, closed points by valuations,
arithmetic residue curves and their constant fields, and completions represented
by exact number-field/valuation data. Match Sage object conventions and
method naming where applicable. **Do not import MCLF at runtime**, create a
hidden dependency on it, or copy its implementation wholesale. Where the
current article's conventions refine or supersede an older MCLF convention,
follow the article and document the distinction rather than copying an
outdated mathematical assumption.

## Public mathematical API

**The user of this package and the mathematician checking its correctness
may be the same person.** Its mathematical algorithms must therefore be
discoverable in the public API and understandable from the documentation.

Prefer established mathematical notation for parameters and local variables:
for example, `F` for a function field, `K` for its constant field, `v_K`
for the valuation on `K`, and `f`, `g`, `x`, `y` for polynomials and
generators. Prefer `F` and `v_K` to names such as `function_field` and
`constant_valuation`. Use the same notation in signatures, implementations,
docstrings and examples, and define its meaning in the documentation.
Use descriptive names for technical options and operations that have no
established mathematical notation.

Public versus private is determined by *mathematical significance*, not
by whether a function is called directly by another module:

- A recognizable mathematical construction, nontrivial computation, or
  correctness-sensitive procedure should be a public function or a public
  method of the natural mathematical object. This includes operations
  used only internally by a larger algorithm. Do not hide such operations
  under leading-underscore names or merely expose them through thin public
  wrappers whose substantive mathematics remains undocumented and private.
- Use private helpers sparingly, where they make the code easier to follow
  or avoid substantial duplication. They can be useful for technical
  operations such as argument coercion, formatting, plumbing between Sage
  interfaces, and elementary data manipulation. Such code must not conceal
  a substantial mathematical lemma or algorithm.
- Input checks concerning mathematical consistency belong naturally in
  the public function or method that uses the input. Prefer keeping checks
  of domains, compatible valuations, and mathematical hypotheses visible
  alongside the construction. Do not extract them into private helpers
  merely because they are input validation.
- Choose methods when the operation belongs naturally to an object, and
  standalone public functions when it does not. Do not introduce artificial
  classes or unnecessary public wrappers. Use simple Sage operations,
  such as type checks and `GaussValuation` construction, directly rather
  than wrapping them in public or private helpers.

For example, constructing a valuation at a prescribed point of an
augmentation path, or finding splitting levels via Newton polygons, is
mathematical work even when called as a helper. By contrast, removing
duplicate list entries is normally technical.

## Mathematical documentation and proof status

For functions and methods, usually begin the first sentence with "Return",
following Sage's docstring style. Use the docstrings of `valuation_infimum`
and `ModelOfProjectiveLine.outgoing_branches` as templates for concise
mathematical documentation. Keep INPUT entries short, specifying types and
defaults; state assumptions immediately afterwards. Omit an empty INPUT
section for a method with no explicit arguments. Begin OUTPUT with a brief
mathematical description of the returned object and its relation to the
input, then explain its constituents only as needed.
Do not repeat generic statements that inconsistent input raises an error.
Document specific error behavior only when it helps the user understand
the interface.

Every substantial mathematical public class, function or method must
document its **mathematical definition**, **INPUT**, **OUTPUT**,
**ASSUMPTIONS** (distinguishing checked facts from supplied hypotheses),
**ALGORITHM**, and, when nontrivial, **MATHEMATICAL JUSTIFICATION**.
Mark missing mathematical justification with **TODO**, rather than a
separate **PROOF STATUS** heading. Explain the mathematical result used to
establish correctness, not merely the sequence of Sage calls. State valuation,
residue-field, Galois/Frobenius and exactness conventions where relevant.
An `EXAMPLES` section must contain executable Sage doctests with `sage:`
prompts and expected outputs where appropriate. Prose or a reference to
examples elsewhere is not a substitute. Include the setup needed to run
the examples independently. For small functions, mathematically trivial
examples are sufficient. Test relevant edge cases such as zero, empty or
singleton inputs, including expected exceptions when these are invalid.
Additional regression and input-validation cases may go in `TESTS`.
Follow the Sage developer guide's
[Writing testable examples](https://doc.sagemath.org/html/en/developer/coding_basics.html#writing-testable-examples).

Module-level docstrings should introduce the underlying mathematics and
public constructions; the README should remain concise and practical.

In particular, make the status of nontrivial correctness claims explicit:

1. **Established with a reference:** cite a precise result in the curated
   bibliography when one is actually available. Explain how its hypotheses
   apply to the implemented algorithm; do not substitute a vague citation
   for a missing argument.
2. **A justified argument without a suitable reference:** state the
   mathematical claim and enough of its argument in the public docstring
   to permit scrutiny. If a complete proof belongs in a future MCLF book
   revision, explicitly record this as a **TODO**, for example:
   `TODO: Include a full proof in a future MCLF book revision.`
   This marker is a planning item, **not** a citation or a claim that the
   current MCLF book already contains the proof.
3. **An unresolved mathematical gap:** say exactly what remains unproved;
   do not label the algorithm as certified on the strength of tests,
   numerical agreement, or plausible reasoning. Escalate nonroutine
   correctness questions rather than silently supplying conjectural proofs
   or broadening the supported inputs.

Avoid imposing verbose boilerplate on routine functions. What matters is
that **all nontrivial mathematical content and its justification are visible
at the documented public interface**. Do not rewrite mathematically
sensitive algorithms solely to improve naming or documentation.

## References and citation policy

Maintain **one small, curated, independent bibliography** in
`docs/references.rst`. It is not a copy of the article's bibliography;
add only sources actually relevant to the mathematical software. Principal
entries are the accompanying article, the developing MCLF book, Julian
Rüth's thesis, and a small number of other necessary sources.

Use Sphinx/reStructuredText citations from public docstrings and module
documentation, e.g. `[Rueth2014]_` or `[MCLF2026]_`, so readers can follow
a link to the actual entry. Give a section/theorem number when verified and
use stable DOI or versioned-source links when available. For evolving works
such as the MCLF book, record which version is cited. Do not invent
references, precise theorem numbers, publication status, or proof claims.
If a result is expected to appear in the MCLF book but is not there, use
the explicit proof-status note instead of an unsupported citation.

Every module must begin with a substantial introductory docstring. Start
with a mathematical title naming the objects, such as "Weil--Deligne
representations", rather than an implementation qualifier. Give a top-down,
self-contained description: introduce the ground field and hypotheses,
define the mathematical objects, then explain their relevant properties
and decompositions. Use the manuscript as a reference for definitions,
conventions and results, as in a mathematical text; do not begin by
describing what a section of the manuscript does. Explain the structure
of the implementation afterwards. Include an `EXAMPLES` section
demonstrating the main user-facing operations with reproducible Sage
examples. Describe implemented operations and current limitations precisely.

Order module definitions as follows: first the main user-facing functions,
then the classes, and finally the helper functions. Separate these parts
with long comment lines of hyphens (`# -----------------------------------`),
with descriptive labels. Omit empty parts rather than adding unnecessary
functions or classes. Within classes, place private helpers after the
user-facing methods where practical.

Keep source lines mostly within 80 columns, including comments, docstrings
and examples. Exceptions are allowed when they improve readability or
preserve literal output; do not change behavior merely to wrap a line.

### Sphinx documentation

The Sphinx tree mirrors the Python modules, with one `automodule` page per
module and a `backends/` subtree. Module docstrings are the principal source
of mathematical documentation; the single `references.rst` page is the
exception for the bibliography. Ensure mathematically substantial public
operations appear in Sphinx's API documentation and their citations resolve.
Do not add thematic, example or experiment pages that duplicate docstrings.
Keep the README short and practical.

For substantial public functions document every argument, its type and
default. Separate unverified mathematical ASSUMPTIONS from INPUT and from
checks actually performed. Describe returned tuples and metadata precisely.
Keep ordinary Sage examples fast; mark instructive expensive examples with
`# long time`, and Magma examples with `# optional - magma` as well.

Update relevant docstrings and module pages alongside code changes. Build
with `make -C docs check` (strict Sphinx); execute pytest and Sage doctests
separately. Ordinary pytest excludes the `slow` marker; select it explicitly
for expensive regressions. Run extended doctests with `--long` and include
Magma when available; include the optional `oscar` tag when the Julia/Hecke
environment is configured. Record actual commands, results and skipped tests.
Generated `docs/_build/` files must not be committed.

**No premature optimization:** first implement the simplest correct, testable
mathematical algorithm. Keep the design small and transparent; do not add
general frameworks, cache layers, fast paths, alternative algorithms, class
hierarchies, precomputed large groups, or speculative interfaces before
a concrete need is established. Share essential Galois/reduction data and
reuse known unramified base changes, but benchmark before engineering further
optimizations. Readability, exactness and mathematical traceability come first.

## Mathematical principles

- Match the current article's conventions exactly, especially arithmetic
  Frobenius, the norm character, local polynomials, Tate twists, dual
  graph cohomology, and `sp_n`.
- Store Artin representations via exact finite-group characters, including
  virtual characters. Do not insist on explicit representation matrices.
- A Weil representation may be a sum of Artin blocks over *different*
  local Galois extensions, each tensored with an unramified character.
- Support Weil–Deligne direct sums of rho tensor sp_n; only n=1,2
  are needed for curves. Do not implement unnecessary equivalence
  or canonical-simplification machinery.
- Prefer the smallest local Galois extension needed to describe a
  representation. A larger field needed temporarily for a permutation
  character calculation is not automatically part of the final output.
- The arithmetic oracle returns **exact global models of local fixed fields
  up to K-isomorphism**, not compatible embeddings or automorphisms of L.
  Keep the identification of its abstract Sage group with the internal
  Galois group consistent across queries (up to inner automorphism only).
- The reduction machine hides the use of type-II valuations from the weight
  modules. It need not know anything about Magma.
- Section 3's general computational input is a curve function field,
  the component valuations V(Y), and the outgoing-branch points B^+_(Y,K)
  on the normalized reduced special fiber, together with a finite Galois
  resolving extension L/K. The cover of P^1 is a separate optional input
  adapter, not a prerequisite of the core algorithm.
- For the graph calculation assume no edge inversions for the **full**
  G=Gal(L^nr/K)-action, hence a G-invariant orientation. Do not require
  geometric components or nodes to be rational over F_L as an additional
  semistability hypothesis.
- The weight-zero and weight-one computations use **one common two-step
  representation-theoretic reconstruction**: first the inertia character
  and Frobenius-orbit types, then the unramified multiplicity factors from
  finitely many Frobenius traces. Only the geometric trace oracles differ.
  Do not duplicate this reconstruction or require the graph module to
  reconstruct all permutation characters over a chosen large quotient.
- Use exact arithmetic whenever mathematically required. A finite-precision
  output is not automatically a certified exact field.

## Implementation discipline

1. Start each task with `git status`; preserve user edits. Work only on
   the explicitly assigned task.
2. Prefer small, mathematically motivated modules, classes and methods in
   the established MCLF/Sage style. Avoid wrappers, unnecessary abstraction,
   premature optimizations, or backwards-compatibility layers in this
   package. Preserve public interfaces unless a change is requested.
3. Expose substantive mathematical operations as public functions or methods
   and document their justification and proof status as specified above.
   Use the curated Sphinx bibliography and keep mathematical documentation
   close to the implementing API, not confined to internal helpers.
4. Add deterministic tests for correct results, wrong hypotheses, edge
   cases, and errors. Distinguish genuine certification from consistency
   checks; use the strongest documented verification level by default.
5. Use Sage/GAP character tables, Sage valuation and finite-field functions,
   and the local Sage/Magma installations where appropriate. Optional
   Magma and Oscar/Hecke tests must be visibly marked/skipped when unavailable.
6. Run the relevant tests and record commands, pass/fail counts, versions
   and performance numbers for benchmarks; do not claim unexecuted tests
   passed.
7. Do not introduce a dependency on the `padic_Galois_data` repository
   or on MCLF at runtime. Study existing code as a source for a
   self-contained implementation when relevant to the assigned task.

### Exceptions and error messages

Classify exceptions by the cause of the failure:

- `TypeError`: an argument has the wrong type.
- `ValueError`: an input value violates a documented assumption, including
  inconsistent caller-supplied data. Identify the argument and requirement.
- `NotImplementedError`: a mathematically valid operation or presentation
  is outside the implemented scope. State the unsupported case. Do not use
  this exception for failed internal consistency checks.
- `AssertionError`: an internal invariant or expected property of a computed
  result fails despite valid inputs. Raise it explicitly with
  `raise AssertionError(...)`, so the check remains active under Python's
  `-O` option. The message must identify the function and failed expectation,
  for example `bug in valuation_infimum: the result is not a lower bound`.
- For external execution failures, preserve the appropriate specific
  exception; use `RuntimeError` only when no more specific type applies.

Distinguish invalid supplied data from incorrectly computed data before
classifying a failure as a bug. Do not disguise unexpected failures as
unsupported operations. If an internal expectation relies on an unproved
mathematical claim, retain its TODO: a failure may reveal an error in the
algorithm or its mathematical justification, and an assertion is not a proof.

## Tests, examples and Git policy

For a package-wide API reorganization, first inventory mathematical
operations hidden in private helpers, their proof status, citation needs,
proposed public home, and compatibility risks. Obtain approval of the plan
before broad renaming or moving of code. Then refactor module by module,
preserving mathematical behavior, diagnostics and regression tests. Do not
mix a documentation/API reorganization with changes to geometric hypotheses
or unrelated algorithmic development.

Organize tests by mathematical purpose, separating representation unit tests,
local arithmetic, reduction geometry and complete curve computations. Retain
regressions for finite precision, inseparability, nontrivial constants, wild
ramification and certification status. Share exact fixtures in `tests/`, not
in historical benchmark scripts. Keep a small set of independently useful
worked curve examples. Avoid duplicate computations merely to test reporting.

**Do not commit, push, merge, reset, rebase, or discard user changes unless
explicitly instructed.**

Report files changed, mathematical and documentation changes, checks actually
run, and unresolved issues. Do not claim that matching numerical invariants
certifies geometric hypotheses or candidate fixed-field identifications.
