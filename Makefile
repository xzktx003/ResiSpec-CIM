PYTHON ?= python3

.PHONY: test figures schematics switch-style paper verify

test:
	CUDA_VISIBLE_DEVICES="" PYTHONPATH=src $(PYTHON) -m pytest tests/ -v

schematics:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/draw_agy_cad_schematics.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/codex_draw_hw_schematics.py

figures:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/plot_agy_isscc_candidates.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/codex_plot_isscc_suite.py

switch-style:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/select_figure_variant.py --all-hw $(or $(HW),A) --all-data $(or $(STYLE),A)

verify:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) scripts/verify_v50_paper.py

paper:
	$(MAKE) -C paper_latex
