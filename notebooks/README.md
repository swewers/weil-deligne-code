# Companion notebooks

These notebooks accompany *Weil–Deligne representations of curves via
semistable reduction*. They live inside the software directory so that a
download of `code/` contains everything needed from this project. Neither
the LaTeX manuscript nor Git is needed to execute them.

Start with [00_setup.ipynb](00_setup.ipynb), which checks the installation.
Then run [01_section_5_1.ipynb](01_section_5_1.ipynb), the superelliptic
example over $\mathbb Q_5$ from Section 5.1. It starts with the article's
high-level call, explains the character decomposition and auxiliary fields,
and checks how the reductions over $K$ and $L$ recover the same answer.
It contains its own imports, equation, explanatory text, expected invariants
and checks; running the setup notebook is not required to initialize its
kernel. The example requires SageMath and Magma, but not Oscar/Hecke.

[02_section_5_2.ipynb](02_section_5_2.ipynb) treats the hyperelliptic example
over $\mathbb Q_2$ from Section 5.2, with the supplied model and resolving
extension. It checks the dihedral inertia character, the Frobenius action
on the graph, and the conductor. It is also self-contained and requires
SageMath and Magma; allow several minutes for the wild local-field computations.

## Install the required software

Commands in `sh` blocks are terminal commands, not Sage notebook cells.

1. Install **SageMath** using the
   [official installation guide](https://doc.sagemath.org/html/en/installation/).
   The package has been tested with SageMath 10.8. On Linux or macOS,
   the [Conda instructions](https://doc.sagemath.org/html/en/installation/conda.html)
   provide a convenient installation route. On Windows, use the WSL route
   in the installation guide and run the software inside the same Linux
   environment. Our backend integration has been tested on Linux.
2. Install **Magma**, including a valid licence/passfile, using its
   [installation instructions](https://magma.maths.usyd.edu.au/magma/faq/install).
   Magma is required for the local Galois computations in the complete
   curve examples, including Section 5.1. It is distributed separately from
   Sage; consult your institution about access. The tested version is 2.29-3.
   Make the `magma` executable available on the `PATH` inherited by Sage.
3. Download or clone the software. In a terminal, change into the directory
   containing `pyproject.toml` and `wd_representations_of_curves/` (`code/`
   in the full repository), then run:

   ```sh
   sage -pip install -e '.[notebooks]'
   sage -n jupyterlab
   ```

   This installs this package and the Jupyter tools into **Sage's Python
   environment**. SageMath and Magma must already be installed; pip does not
   install them. The editable install keeps imports aligned with this copy
   of the source. Keep this directory in place; rerun the install command
   if you move it. A writable Sage environment, such as a personal Conda
   environment, avoids administrator privileges.

Open `notebooks/00_setup.ipynb` and select the **SageMath** kernel. Use
**Restart Kernel and Run All Cells**. The required checks should complete
without an error and print the Sage and Magma versions. A plain Python
kernel will not understand the Sage syntax used in the example notebooks.
See Sage's [Jupyter setup instructions](https://doc.sagemath.org/html/en/installation/launching.html)
if the SageMath kernel is absent. No MCLF installation is required.

## Optional Oscar/Hecke backend

The full Section 5.1 computation works with SageMath and Magma; Julia is not
required for that example. The optional backend provides residual polynomial
factorization through **Hecke.jl**, part of the OSCAR system. It does not
replace Magma's local Galois oracle. A full Oscar.jl installation is not
required: **Hecke.jl and JSON3.jl** suffice.

Install [Julia](https://julialang.org/downloads/) (1.10 or later), then create
the separate environment used by the backend:

```sh
julia --project="$HOME/.local/share/wd-oscar" -e '
using Pkg
Pkg.add([PackageSpec(name="Hecke", version="0.41.1"),
         PackageSpec(name="JSON3", version="1.14.3")])
Pkg.pin(["Hecke", "JSON3"])
'
```

This is the same environment documented in the [package README](../README.md).
The tested versions are Julia 1.10.13, Hecke 0.41.1 and JSON3 1.14.3. Keep
the environment's `Project.toml` and `Manifest.toml` with your results if
you need to reproduce its resolved dependencies. Package installation
requires Internet access; factorization calls do not install anything.

To use different locations, set these variables **before launching Jupyter**:

```sh
export WD_OSCAR_JULIA=/path/to/julia
export WD_OSCAR_PROJECT=/path/to/julia/project
sage -n jupyterlab
```

Replace the two example paths with your own. If Oscar is already installed,
the selected Julia project must still make both `Hecke` and `JSON3` directly
available. In `00_setup.ipynb`, set `check_oscar = True` and rerun the optional
check. It performs a small factorization through the actual backend and
prints the versions it used. Example notebooks that offer this backend will
select it explicitly with `fallback=oscar_factor`; Sage tries its native
factorization first, so a selected fallback may remain unused.

## Running and saving notebooks

Each mathematical notebook is executable from a fresh Sage kernel,
from top to bottom, using the public package interface. Setup instructions
and requirements also appear at its start. No absolute paths, files
outside the downloaded software, or state from another notebook will be
required. Outputs distinguish arithmetic verification from geometric
hypotheses and retain the `data` returned by the computation.

We keep the `.ipynb` source files **without cell outputs or execution counts**
in Git. The ignore rules exclude checkpoints, executed copies, exports and
figures placed in `_output/`. They cannot ignore outputs embedded inside a
tracked `.ipynb` file: after interactive execution, clear all cell outputs
before saving a source notebook for a commit. This also prevents machine
paths, timings and large displays from entering the source history.

For a reproducible run that leaves the source untouched, use these commands
from the directory containing `pyproject.toml`:

```sh
mkdir -p notebooks/_output
sage -python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=600 \
  --output=00_setup \
  --output-dir=notebooks/_output notebooks/00_setup.ipynb
sage -python -m nbconvert --to html \
  --output-dir=notebooks/_output notebooks/_output/00_setup.ipynb
```

The executed `.ipynb` and HTML file are available in `notebooks/_output/`
for sharing or a release archive. These commands deliberately write separate
copies; the first command also provides a batch check that stops on errors.
For the Section 5.1 example, replace `00_setup` with `01_section_5_1` in these
commands. Its full execution and export commands also appear in the notebook.
For longer examples, increase the timeout as directed in that notebook.
For Section 5.2, use `02_section_5_2` and a timeout of `1800`.
Use `_output/` for saved figures, logs and data as well.

If you have executed a source notebook interactively, first save or export
any results you want to retain, then clear its outputs with Jupyter's menu
or, from the software directory:

```sh
sage -python -m nbconvert --clear-output notebooks/00_setup.ipynb
```

The last command changes the named notebook in place. Replace the filename
with the example you edited. `git diff` should then contain only intended
changes to its text and code. See the
[nbconvert command guide](https://nbconvert.readthedocs.io/en/latest/usage.html)
for other export formats. Executed copies will be distributed separately
from the source notebooks so that readers can inspect the results without
repeating the computations.

## Troubleshooting

- **VS Code reports “unknown cell language: sage”:** reopen the notebook
  after updating to the current source. The notebook uses Python as its
  editor language, matching the language information returned by Sage.
  Keep **SageMath** selected as the execution kernel; a Python label on a
  code cell does not change that kernel. No additional Sage extension is
  required to execute these notebooks.
- **VS Code underlines Sage syntax or names such as `R.<x>` and `QQ`:**
  Pylance checks ordinary Python and does not understand Sage's preparser
  or automatically supplied names. To suppress these diagnostics locally,
  add `"python.analysis.ignore": ["notebooks/**/*.ipynb"]` to your
  `.vscode/settings.json` with the repository root opened as the workspace.
  This directory is ignored by Git. Run
  **Python: Restart Language Server** from the command palette if existing
  warnings persist. This suppresses all Pylance diagnostics in these
  notebooks; Sage still reports execution errors. Python source files
  retain their usual diagnostics. See the
  [Pylance notebook guide](https://github.com/microsoft/pylance-release/blob/main/docs/howto/notebook-troubleshooting.md)
  for the distinction between notebook execution and static analysis.
- **`show(WD)` displays LaTeX source in VS Code:** Sage also supplies an
  HTML version with embedded math, which VS Code may display literally.
  Use `from IPython.display import display, Math` followed by
  `display(Math(latex(WD)))` to send the formula directly to the math
  renderer. The Section 5.1 notebook uses this form. A plain-text
  alternative is `print(WD.describe(character_tables=True))`.
- **Table entries appear with literal math delimiters such as `\(2\)`:**
  this is the same HTML-rendering issue. The Section 5.1 notebook uses
  its `display_table` helper to emit Markdown tables with inline math.
  After updating the notebook, rerun the cell that imports `Math` and
  defines this helper before rerunning table cells. Existing outputs
  retain their old format until their cells are run again.
- **The package cannot be imported:** run the editable-install command with
  the same Sage installation used by the notebook kernel, then restart the
  kernel. The setup notebook prints the package path to identify the copy
  actually in use.
- **Magma cannot start:** check its installation, licence and `PATH` in the
  terminal from which Jupyter is launched. Sage, Magma and the Julia backend
  must be accessible in that environment; having them on a different host
  or only on the Windows side of a WSL setup is not sufficient.
- **Oscar cannot start:** check `WD_OSCAR_JULIA`, `WD_OSCAR_PROJECT`, and that
  `using Hecke, JSON3` works in the selected Julia project. The first call
  can take longer while Julia compiles its packages.
- **Auxiliary-field verification reports insufficient precision:** the
  notebook may be rerun with a larger `precision`, preserving full
  verification. Follow the example's instructions rather than switching to
  conditional field identification merely to get an answer.
