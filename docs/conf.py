"""Sphinx configuration for Weil--Deligne representations of curves.

Follow the mathematical, autodoc and reStructuredText conventions of MCLF.
The documentation deliberately imports the real SageMath package: an
environment without Sage cannot validate these mathematical interfaces.
"""

from pathlib import Path
import sys

# Import the in-tree package under Sage rather than an installed stale copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "Weil--Deligne representations of curves"
copyright = "2026, Stefan Wewers and collaborators"
author = "Stefan Wewers and collaborators"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "sphinx_rtd_theme",
]

source_suffix = ".rst"
master_doc = "index"
exclude_patterns = ["_build"]
default_role = "math"
todo_include_todos = True

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
add_module_names = False

# Keep navigation at module level; API entries remain in the index and search.
toc_object_entries = False

# Sage's base class is external to this manual. Keep its name visible
# without requiring a network-fetched Sage inventory for offline builds.
nitpick_ignore = [("py:class", "sage.structure.sage_object.SageObject")]

# Use the Read the Docs defaults, as in MCLF's published documentation.
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["api-lists.css"]
html_title = "Weil--Deligne representations of curves"
html_show_sourcelink = True
pygments_style = "sphinx"


def _render_blank_lines(app, what, name, obj, options, lines):
    """Hide doctest blank-line markers only in the rendered documentation."""
    lines[:] = ["" if line.strip() == "<BLANKLINE>" else line
                for line in lines]


def setup(app):
    app.connect("autodoc-process-docstring", _render_blank_lines)
