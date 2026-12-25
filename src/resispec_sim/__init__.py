"""ResiSpec-CIM: Residency-Aware Block-Diffusion Speculative Decoding Simulator
on Heterogeneous SRAM-CIM and 3D Hybrid-Bonding DRAM-NMP for Sparse MoE LLMs.
"""

from .macro_models import (
    CIMSramEvaluator,
    CIMMacroEvalResult,
    ModelArchSpec,
    DEFAULT_MODEL_SPEC,
    QWEN36_35B_SPEC,
    QWEN4_35B_SPEC,
    CLOVER_35B_SPEC,
    QWEN3_30B_A3B_SPEC,
    FINE_64E_SPEC,
    MIXTRAL_8X7B_SPEC,
    logic_die_area_breakdown_mm2,
)
from .h2_nmp_models import (
    H2NMPEvaluator,
    NMPHardwareSpec,
    NMPEvalResult,
)
from .placement import (
    PinningResult,
    BankPlacementResult,
    fit_pinning_policy,
    fit_bank_placement,
)
from .ra_prism_scheduler import (
    RAPRISMHardwareController,
    RAPRISMConfig,
    StaticWScheduler,
    AdaEDLScheduler,
    EVICTThresholdScheduler,
    DSparkScheduler,
    VanillaPRISMScheduler,
    FinePRISMScheduler,
    TIERS_8WAY,
)
from .simulator import (
    SystemConfig,
    SimulationResult,
    ResiSpecSimulator,
    bootstrap_micro_and_macro_ci,
)

__all__ = [
    "CIMSramEvaluator",
    "CIMMacroEvalResult",
    "ModelArchSpec",
    "DEFAULT_MODEL_SPEC",
    "QWEN36_35B_SPEC",
    "QWEN4_35B_SPEC",
    "CLOVER_35B_SPEC",
    "QWEN3_30B_A3B_SPEC",
    "FINE_64E_SPEC",
    "MIXTRAL_8X7B_SPEC",
    "H2NMPEvaluator",
    "NMPHardwareSpec",
    "NMPEvalResult",
    "PinningResult",
    "BankPlacementResult",
    "fit_pinning_policy",
    "fit_bank_placement",
    "RAPRISMHardwareController",
    "RAPRISMConfig",
    "StaticWScheduler",
    "AdaEDLScheduler",
    "EVICTThresholdScheduler",
    "DSparkScheduler",
    "VanillaPRISMScheduler",
    "FinePRISMScheduler",
    "TIERS_8WAY",
    "logic_die_area_breakdown_mm2",
    "SystemConfig",
    "SimulationResult",
    "ResiSpecSimulator",
    "bootstrap_micro_and_macro_ci",
]
