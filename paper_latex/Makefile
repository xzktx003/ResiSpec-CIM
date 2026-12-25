# ==========================================================================
# Makefile for ResiSpec-CIM IEEEtran LaTeX Manuscript
# Produces:
#   - ResiSpec_CIM_arXiv.pdf       (\anonymousfalse)
#   - ResiSpec_CIM_DoubleBlind.pdf (\anonymoustrue)
#   - ResiSpec_CIM_arXiv_source.tar.gz (clean arXiv submission bundle)
# ==========================================================================

TINYTEX_BIN := $(HOME)/.TinyTeX/bin/x86_64-linux
ifneq ("$(wildcard $(TINYTEX_BIN)/pdflatex)","")
  export PATH := $(TINYTEX_BIN):$(PATH)
endif

PDFLATEX := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   := bibtex

ARXIV_PDF   := ResiSpec_CIM_arXiv.pdf
BLIND_PDF   := ResiSpec_CIM_DoubleBlind.pdf
ARXIV_TAR   := ResiSpec_CIM_arXiv_source.tar.gz
VECTOR_FIGS := $(sort $(wildcard figures/*.pdf))
VECTOR_SOURCES := $(sort $(wildcard $(VECTOR_FIGS:.pdf=.svg) $(VECTOR_FIGS:.pdf=.editable.svg)))

.PHONY: all arxiv doubleblind tarball clean

all: doubleblind arxiv tarball

arxiv: main.tex references.bib IEEEtran.cls IEEEtran.bst $(VECTOR_FIGS)
	sed -i 's/^\\anonymoustrue/\\anonymousfalse/' main.tex
	$(PDFLATEX) main.tex
	$(BIBTEX) main
	$(PDFLATEX) main.tex
	$(PDFLATEX) main.tex
	cp -f main.pdf $(ARXIV_PDF)

doubleblind: main.tex references.bib IEEEtran.cls IEEEtran.bst $(VECTOR_FIGS)
	sed -i 's/^\\anonymousfalse/\\anonymoustrue/' main.tex
	$(PDFLATEX) main.tex
	$(BIBTEX) main
	$(PDFLATEX) main.tex
	$(PDFLATEX) main.tex
	cp -f main.pdf $(BLIND_PDF)
	sed -i 's/^\\anonymoustrue/\\anonymousfalse/' main.tex

tarball: arxiv
	tar --owner=0 --group=0 --numeric-owner -czf $(ARXIV_TAR) main.tex IEEEtran.cls IEEEtran.bst references.bib main.bbl $(VECTOR_FIGS) $(VECTOR_SOURCES)

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
