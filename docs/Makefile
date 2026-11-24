# Sphinx documentation, following the MCLF docs/Makefile convention.
# Use the same Python/Sage environment as the mathematical code.
SPHINXBUILD ?= sage -python -m sphinx
SPHINXOPTS  ?=
SOURCEDIR  = .
BUILDDIR   = _build

.PHONY: html latex text linkcheck check clean help

help:
	@echo "Use make html, check, latex, text, linkcheck or clean."
	@echo "Build with Sage: $(SPHINXBUILD)"

html:
	$(SPHINXBUILD) -b html $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/html

check:
	$(SPHINXBUILD) -E -n -W --keep-going -b html $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/html

latex:
	$(SPHINXBUILD) -b latex $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/latex

text:
	$(SPHINXBUILD) -b text $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/text

linkcheck:
	$(SPHINXBUILD) -b linkcheck $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/linkcheck

clean:
	rm -rf $(BUILDDIR)
