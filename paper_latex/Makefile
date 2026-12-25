# ==========================================================================
# Makefile for ResiSpec-CIM IEEEtran LaTeX Manuscript
# Produces:
#   - ResiSpec_CIM_arXiv.pdf                 (\anonymousfalse)
#   - ResiSpec_CIM_DoubleBlind.pdf           (\anonymoustrue)
#   - ResiSpec_CIM_arXiv_source.tar.gz       (clean arXiv submission bundle)
#   - ResiSpec_CIM_DoubleBlind_source.tar.gz (anonymized review source bundle)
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
BLIND_TAR   := ResiSpec_CIM_DoubleBlind_source.tar.gz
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
	@BLIND_STAGE=$$(mktemp -d) && \
	python3 -c 'import pathlib, sys; txt = pathlib.Path("main.tex").read_text(encoding="utf-8"); s1 = txt.index("% All authors share one affiliation."); e1 = txt.index("\\IEEEoverridecommandlockouts"); txt = txt[:s1] + "\\newcommand{\\RepoLink}{\\textit{[Anonymous Artifact Repository for Double-Blind Review]}}\n\n" + txt[e1:]; txt = txt.replace("\\ifanonymous\n  \\hypersetup{pdfauthor={Anonymous Authors}}\n\\else\n  \\hypersetup{pdfauthor={\\AuthorNames}}\n\\fi", "\\ifanonymous\n  \\hypersetup{pdfauthor={Anonymous Authors}}\n\\fi"); txt = txt.replace("\\ifanonymous\n  \\IEEEauthorblockN{Anonymous Authors}\n  \\IEEEauthorblockA{Paper under Double-Blind Review}\n\\else\n  \\IEEEauthorblockN{\\AuthorNames}\n  \\IEEEauthorblockA{\\AuthorAffils}\n\\fi", "\\IEEEauthorblockN{Anonymous Authors}\n  \\IEEEauthorblockA{Paper under Double-Blind Review}"); pathlib.Path(sys.argv[1], "main.tex").write_text(txt, encoding="utf-8")' "$$BLIND_STAGE" && \
	cp -r IEEEtran.cls IEEEtran.bst references.bib main.bbl figures "$$BLIND_STAGE/" && \
	tar --owner=0 --group=0 --numeric-owner -C "$$BLIND_STAGE" -czf "$(CURDIR)/$(BLIND_TAR)" main.tex IEEEtran.cls IEEEtran.bst references.bib main.bbl $(VECTOR_FIGS) $(VECTOR_SOURCES) && \
	rm -rf "$$BLIND_STAGE"
	sed -i 's/^\\anonymoustrue/\\anonymousfalse/' main.tex

tarball: arxiv
	tar --owner=0 --group=0 --numeric-owner -czf $(ARXIV_TAR) main.tex IEEEtran.cls IEEEtran.bst references.bib main.bbl $(VECTOR_FIGS) $(VECTOR_SOURCES)

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
