# ResiSpec-CIM

**ResiSpec-CIM: Rethinking SRAM-CIM and 3D Near-Memory Co-Design for Hybrid GDN-MoE Speculative Inference**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper: IEEEtran PDF](https://img.shields.io/badge/Paper-IEEEtran%20LaTeX%20%26%20PDF-crimson)](paper_latex/ResiSpec_CIM_arXiv.pdf)
[![RTL: Verilog-2005](https://img.shields.io/badge/RTL-Synthesizable%20204--Pin%20SoC-emerald)](rtl/)

---

## 1. Overview

**ResiSpec-CIM** addresses the constrained end-to-end throughput optimization problem $T(W) = T_{\mathrm{draft}}(W) + T_{\mathrm{verify}}(W) + T_{\mathrm{exposed}}(W)$ for speculative block-diffusion decoding (`DFlash-6L / DFlash2-5L`) on hybrid linear-attention (`30-Layer Gated Delta Network + 10-Layer GQA`, e.g., `Qwen3.6-35B-A3B`) and ultra-fine-grained sparse Mixture-of-Experts (`256E / 128E Top-8`, e.g., `Qwen3-30B-A3B`) models under edge silicon area, average power, and on-die 6T SRAM capacity budgets:

1. **Bank-Conflict-Aware Speculative Execution (`nmp_po2_spill_arbiter_v5` + `ra_prism_v5_ctrl`)**: Across `131,300` held-out layer-windows of `Qwen3.6-35B-A3B`, identical distinct expert footprints ($U=24$) exhibit a `4.0x` 16-bank queue spread (`2–8`, $R^2=0.714$). Leakage-free offline co-activation graph coloring (`DSATUR`), zero-LUT bit-slice routing (`[16*b +: cap]` supporting $E \in \{8,64,128,256\}$), Top-25% `Power-of-Two (Po2)` dual-home shadow placement, and 2-way `Normal-Ch` DDR spillover cut P99 bank depth by `37.5%–60.0%` (lifting $R^2$ to `0.882`, mean peak depth `-20.6%` to `-22.2%`). Coupling post-spill bank costs into the 3-stage multiplier-free `ra_prism_v5_ctrl` (`12.0 ns @ 250 MHz`, `0.1294 mm²`, `24-bit uQ8.16`) outperforms device-resident `HybridSpec` (`+2.2%` iso-substrate, `+21.0%` over modulo), footprint-only, and bank-blind `Fine-PRISM` schedulers under `100%` lossless parity.
2. **Cross-Tier Asynchronous Rank-$k$ GDN State Commit (`gdn_rankk_commit_v5`)**: Co-locates `15.00 MiB` FP8 (or `11.72 MiB` Block-32 E8M0 `MXFP6`) 30-layer GDN states, `2.87 MiB` Rank-1 Ring Delta-Log FIFO, and `6.13 / 9.41 MiB` (`627 / 963 tok`) Hybrid KV inside `24.00 MiB` odd/even `Banked-1R1W` 6T SRAM (`1,024 GB/s`). The modeled `32–64`-slice (`2.28–4.55 mm²`) engine merges arbitrary partial acceptances into $\lceil k_{\mathrm{acc}}/8 \rceil \in \{1,2\}$ passes hidden asynchronously behind independent Tier-1 NMP drafting—cutting mean exposed stall to **`0.697 us`** (`P50 = P95 = 0.0 us`, **`40.0x`** below synchronous `DeltaLog` and **`23.6x`** below verify-fused `SpecLA`) while 20-bit fused writeback restores live 30-layer `MXFP6` Top-1 parity from `75.0%` (sequential) to `100.0%`.
3. **Rethinking Iso-Area `SRAM-CIM` vs. `3D-HB All-NMP` Co-Design**: Combines `18 MiB SCR=32 fc-CIM + 16-ch 3D-HB NMP-Draft` (`0 B` external-to-CIM bitline write traffic, bypassing the `204.8 GB/s` CIM write ceiling) to project **`1,340.17 tok/s` (`82.01 tok/J`, `16.34 W`, `197.78 mm²`)** on `Qwen3.6-35B-A3B` and **`1,025.81 tok/s` (`72.54 tok/J`, `183.63 mm²`)** on `Qwen3-30B-A3B`, while establishing across `8–24` NMP channels that `0 MiB All-NMP` cuts logic die area by `41.9%–45.1%` (`114.91 mm²`, `10.93 tok/s/mm²`) at `0.2%–0.8%` throughput cost, and reinvesting saved silicon into KV SRAM (`1,279.58 tok/s @ 2K`) or `20–24` NMP channels (`1,703.00 tok/s @ 2K`) beats `18 MiB fc-CIM` by `1.01x–1.37x`.

---

## 2. Repository Structure

```text
ResiSpec-CIM/
├── paper_latex/                  # Full English IEEEtran double-column LaTeX source & compiled PDFs
│   ├── main.tex                  # Main manuscript (\anonymousfalse for arXiv; \anonymoustrue for double-blind)
│   ├── references.bib            # Complete 66-entry verified BibTeX database
│   ├── ResiSpec_CIM_arXiv.pdf    # Preprint PDF with authors
│   ├── ResiSpec_CIM_DoubleBlind.pdf
│   ├── ResiSpec_CIM_arXiv_source.tar.gz
│   ├── ResiSpec_CIM_DoubleBlind_source.tar.gz
│   └── figures/                  # 16 vector PDF + 300-DPI PNG figures
├── rtl/                          # Synthesizable Verilog-2005 RTL (204-pin single-clock digital subsystem)
│   ├── resispec_soc_top_v5.v     # Top-level digital control & state transaction SoC
│   ├── gdn_rankk_commit_v5.v     # One 16-lane GDN slice, replicated 64 times in the system model
│   ├── ra_prism_v5_ctrl.v        # 3-stage multiplier-free Dinkelbach controller (24-bit uQ8.16)
│   ├── nmp_po2_spill_arbiter_v5.v# Zero-LUT [16*b +: cap] Po2 + Normal-Ch Spill arbiter
│   ├── w4a8_probe_top8_v5.v      # 4-layer W4A8 router lookahead probe engine
│   └── tb_resispec_soc_e2e.v     # Cycle-accurate Icarus / Verilator testbench
├── src/resispec_sim/             # Calibrated cycle-level heterogeneous CIM + 3D-HB NMP simulator
├── scripts/                      # Experiment runners, EDA synthesis/PnR flows, & ISSCC/JSSC figure generators
├── tests/                        # CPU-only pytest verification suite (RTL bit-exactness & physical invariants)
├── data/                         # Coupled real-model DFlash & MoE routing evaluation traces (.npz / .json)
├── results/                      # Verified JSON experimental & EDA signoff ledgers + ECP5-85K .bit bitstream
└── docs/                         # Chinese flagship manuscript, consolidated evidence JSON, & candidate figures
```

---

## 3. Quickstart & Reproducibility (CPU-Only)

All simulation, verification, and figure-rendering workflows run deterministically on CPU (`CUDA_VISIBLE_DEVICES=""`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 1. Run the verification test suite
CUDA_VISIBLE_DEVICES="" pytest tests/ -v

# 2. Verify manuscript-to-JSON numerical integrity
CUDA_VISIBLE_DEVICES="" python scripts/verify_v50_paper.py

# 3. Reproduce the 16 figures in the manuscript
CUDA_VISIBLE_DEVICES="" python scripts/select_figure_variant.py --all-data C --set fig1_v50_unified_architecture D2 --set fig_hw_gdn_rankk_datapath D2 --set fig_hw_raprism_po2_circuit D

# 4. Compile the English IEEEtran LaTeX paper (requires pdflatex + bibtex)
make -C paper_latex
```

### Manuscript editions

| Edition | PDF | LaTeX sources |
| --- | --- | --- |
| Preprint with authors, affiliation, contact email and repository link | [Preprint PDF](paper_latex/ResiSpec_CIM_arXiv.pdf) | [arXiv source archive](paper_latex/ResiSpec_CIM_arXiv_source.tar.gz) |
| Anonymous review copy | [Review PDF](paper_latex/ResiSpec_CIM_DoubleBlind.pdf) | [Anonymized source archive](paper_latex/ResiSpec_CIM_DoubleBlind_source.tar.gz) |

`make -C paper_latex` builds both 16-page PDFs and both source archives. The separate review archive omits the author definitions and repository URL. Setting `\anonymoustrue` in [main.tex](paper_latex/main.tex) hides them in the PDF but leaves them in the source.

Figures 1 and 2 use D2. Figure 5 uses D ([SVG](paper_latex/figures/fig_hw_raprism_po2_circuit.svg), [editable SVG](paper_latex/figures/fig_hw_raprism_po2_circuit.editable.svg), [vector PDF](paper_latex/figures/fig_hw_raprism_po2_circuit.pdf)). Figures 3, 4 and 6–16 use C (DAC light). The filenames follow the plotting scripts, so [Figure 4](paper_latex/figures/fig3_moe_skew_w4a8_probes_and_po2_conflicts.pdf) starts with `fig3_moe_skew`.

---

## 4. License

Released under the [MIT License](LICENSE).
