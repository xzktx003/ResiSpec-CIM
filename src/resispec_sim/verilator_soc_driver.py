"""Python ctypes Driver & Bit-Exact Submodule Twins for Compiled Verilator ResiSpec-CIM v5.0 SoC.

Drives `build/verilator/libresispec_soc.so` (`resispec_full_system_sim_top` wrapping
`resispec_soc_top_v5`) cycle-by-cycle over 500 MHz (2.0 ns) clock ticks.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SO_PATH = PROJECT_ROOT / "build/verilator/libresispec_soc.so"


def _pack_u256_words8(mask: int) -> List[int]:
    m = int(mask) & ((1 << 256) - 1)
    return [(m >> (32 * w)) & 0xFFFFFFFF for w in range(8)]


def _sign_ext_4(v: int) -> int:
    x = v & 0xF
    return x - 16 if x >= 8 else x


def _sign_ext_8(v: int) -> int:
    x = v & 0xFF
    return x - 256 if x >= 128 else x


class W4A8ProbeTop8Hardware:
    """Bit-exact Python twin matching rtl/w4a8_probe_top8_v5.v."""

    def __init__(self) -> None:
        self.probe_expert_mask: int = 0
        self.top8_ids: Tuple[int, ...] = (0,) * 8
        self.probe_cycles: int = 0

    def run(
        self,
        *,
        clear_mask: bool,
        num_experts: int,
        chunks_per_expert: int,
        act_chunks_q8: Sequence[Sequence[int]],
        wgt_chunks_q4: Sequence[Sequence[Sequence[int]]],
        group_scales_q8: Sequence[Sequence[int]],
    ) -> Tuple[int, Tuple[int, ...], int]:
        if clear_mask:
            self.probe_expert_mask = 0
        n_exp = max(1, int(num_experts))
        n_chk = max(1, int(chunks_per_expert))
        top_val = [-(2**31 - 1)] * 8
        top_id = [0] * 8

        for e in range(n_exp):
            acc = 0
            for c in range(n_chk):
                dot = 0
                for lane in range(16):
                    a_i = _sign_ext_8(int(act_chunks_q8[c][lane]))
                    w_i = _sign_ext_4(int(wgt_chunks_q4[e][c][lane]))
                    dot += a_i * w_i
                sc = _sign_ext_8(int(group_scales_q8[e][c]))
                acc += dot * sc
            for slot in range(8):
                if acc > top_val[slot]:
                    top_val.insert(slot, acc)
                    top_id.insert(slot, e & 0xFF)
                    top_val.pop()
                    top_id.pop()
                    break

        for m in range(min(8, n_exp)):
            self.probe_expert_mask |= 1 << top_id[m]
        self.top8_ids = tuple(top_id)
        self.probe_cycles = 1 + n_exp * n_chk + 1
        return self.probe_expert_mask, self.top8_ids, self.probe_cycles


class NMPPo2SpillArbiterHardware:
    """Bit-exact Python twin matching rtl/nmp_po2_spill_arbiter_v5.v."""

    def __init__(self) -> None:
        self.pinned_mask: int = 0
        self.dual_homed_mask: int = 0
        self.prim_bank = [i & 0xF for i in range(256)]
        self.shad_bank = [(i + 5) & 0xF for i in range(256)]

    def configure_expert(self, idx: int, is_pinned: bool, is_dual: bool, prim_b: int, shad_b: int) -> None:
        eid = int(idx) & 0xFF
        if is_pinned:
            self.pinned_mask |= 1 << eid
        else:
            self.pinned_mask &= ~(1 << eid)
        if is_dual:
            self.dual_homed_mask |= 1 << eid
        else:
            self.dual_homed_mask &= ~(1 << eid)
        self.prim_bank[eid] = int(prim_b) & 0xF
        self.shad_bank[eid] = int(shad_b) & 0xF

    def dispatch_layer(
        self, req_mask: int, spill_budget: int = 2
    ) -> Dict[str, Any]:
        req = int(req_mask) & ((1 << 256) - 1)
        hot_mask = req & self.pinned_mask
        cold_mask = req & (~self.pinned_mask)
        single_vec = cold_mask & (~self.dual_homed_mask)
        dual_vec = cold_mask & self.dual_homed_mask

        bank_q = [0] * 16
        bank_spilled = [0] * 16
        norm_q = [0] * 4
        n_single = 0
        n_dual = 0

        v = single_vec
        while v:
            lsb = (v & -v).bit_length() - 1
            bank_q[self.prim_bank[lsb]] += 1
            n_single += 1
            v &= v - 1

        v = dual_vec
        while v:
            lsb = (v & -v).bit_length() - 1
            pb = self.prim_bank[lsb]
            sb = self.shad_bank[lsb]
            pick = pb if bank_q[pb] <= bank_q[sb] else sb
            bank_q[pick] += 1
            n_dual += 1
            v &= v - 1

        norm_lane = 0
        spills = 0
        spill_cfg = int(spill_budget) & 0x7
        while spill_cfg != 0 and spills < 4:
            elig_b = None
            elig_d = 0
            for b in range(16):
                if bank_q[b] > 1 and bank_spilled[b] < spill_cfg:
                    if elig_b is None or bank_q[b] > elig_d:
                        elig_b = b
                        elig_d = bank_q[b]
            if elig_b is None:
                break
            bank_q[elig_b] -= 1
            bank_spilled[elig_b] += 1
            norm_q[norm_lane] += 1
            norm_lane = (norm_lane + 1) & 0x3
            spills += 1

        return {
            "hot_hits": hot_mask.bit_count(),
            "cold_dispatched": cold_mask.bit_count(),
            "max_bank_depth": max(bank_q) if bank_q else 0,
            "spilled_cnt": spills,
            "bank_queues": tuple(bank_q),
            "norm_queues": tuple(norm_q),
            "arbiter_overhead_cycles": 1 + (n_single + 1) + (n_dual + 1) + (spills + 1) + 1,
        }


class VerilatorSoCDriver:
    """ctypes wrapper driving compiled `resispec_full_system_sim_top` @ 500 MHz."""

    def __init__(self, so_path: Path = DEFAULT_SO_PATH) -> None:
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path}; run scripts/build_verilator_soc.py first.")
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_api()
        self._handle = self._lib.resispec_sim_create()
        if not self._handle:
            raise RuntimeError("Failed to allocate Verilator SoC handle")

    def _bind_api(self) -> None:
        L = self._lib
        L.resispec_sim_create.restype = ctypes.c_void_p
        L.resispec_sim_destroy.argtypes = [ctypes.c_void_p]
        L.resispec_sim_open_vcd.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.resispec_sim_open_vcd.restype = ctypes.c_int
        L.resispec_sim_close_vcd.argtypes = [ctypes.c_void_p]
        L.resispec_sim_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.resispec_sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.resispec_sim_csr_write.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32]
        L.resispec_sim_csr_read.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        L.resispec_sim_csr_read.restype = ctypes.c_uint32
        L.resispec_sim_cfg_write.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint32]
        L.resispec_sim_wait_idle.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.resispec_sim_wait_idle.restype = ctypes.c_int
        L.resispec_sim_batch_write_cand_tier.argtypes = [
            ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ]
        L.resispec_sim_write_verify_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        L.resispec_sim_run_n_layers_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint8,
        ]
        L.resispec_sim_run_n_layers_verify.restype = ctypes.c_int
        L.resispec_sim_get_dbg_sram0.argtypes = [ctypes.c_void_p]
        L.resispec_sim_get_dbg_sram0.restype = ctypes.c_uint32

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.resispec_sim_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def open_vcd(self, vcd_path: Path) -> None:
        vcd_path.parent.mkdir(parents=True, exist_ok=True)
        rc = self._lib.resispec_sim_open_vcd(self._handle, str(vcd_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"open_vcd failed for {vcd_path}")

    def close_vcd(self) -> None:
        self._lib.resispec_sim_close_vcd(self._handle)

    def reset(self, cycles: int = 4) -> None:
        self._lib.resispec_sim_reset(self._handle, int(cycles))

    def step(self, cycles: int = 1) -> None:
        self._lib.resispec_sim_step(self._handle, int(cycles))

    def csr_write(self, addr: int, sub: int, data: int) -> None:
        self._lib.resispec_sim_csr_write(self._handle, int(addr) & 0xFF, int(sub) & 0x7, int(data) & 0xFFFFFFFF)

    def csr_read(self, addr: int, sub: int = 0) -> int:
        return int(self._lib.resispec_sim_csr_read(self._handle, int(addr) & 0xFF, int(sub) & 0x7))

    def sim_cfg_write(self, addr: int, data: int) -> None:
        self._lib.resispec_sim_cfg_write(self._handle, int(addr) & 0xF, int(data) & 0xFFFFFFFF)

    def wait_idle(self, max_cycles: int = 2_000_000) -> int:
        rc = self._lib.resispec_sim_wait_idle(self._handle, int(max_cycles))
        if rc < 0:
            raise TimeoutError(f"Verilator SoC did not return IDLE within {max_cycles} cycles")
        return int(rc)

    def wait_idle_after_csr(self, max_cycles: int = 2_000_000) -> int:
        """Match Verilog `task wait_idle` starting with 1 posedge step before polling soc_busy."""
        self.step(1)
        return self.wait_idle(max_cycles)

    def configure_behavioral_timers(
        self,
        *,
        draft_cycles: int,
        dense_base_cycles: int,
        hot_cim_cyc_per_exp: int,
        nmp_cyc_per_exp: int,
        norm_cyc_per_exp: int,
        seq_gdn_extra_cycles: int = 0,
        nmp_override_cycles: int = 0,
        norm_override_cycles: int = 0,
    ) -> None:
        self.sim_cfg_write(0, draft_cycles)
        self.sim_cfg_write(1, dense_base_cycles)
        self.sim_cfg_write(2, ((nmp_cyc_per_exp & 0xFFFF) << 16) | (hot_cim_cyc_per_exp & 0xFFFF))
        self.sim_cfg_write(3, norm_cyc_per_exp & 0xFFFF)
        self.sim_cfg_write(4, seq_gdn_extra_cycles)
        self.sim_cfg_write(5, nmp_override_cycles)
        self.sim_cfg_write(6, norm_override_cycles)

    def seed_gdn_sram(self, pattern_u32: int = 0x11223344) -> None:
        self.sim_cfg_write(7, pattern_u32)

    def configure_placement(
        self,
        *,
        pinned_mask: int,
        dual_homed_mask: int,
        prim_banks: Sequence[int],
        shad_banks: Sequence[int],
    ) -> None:
        for idx in range(256):
            is_p = (pinned_mask >> idx) & 1
            is_d = (dual_homed_mask >> idx) & 1
            pb = int(prim_banks[idx]) & 0xF
            sb = int(shad_banks[idx]) & 0xF
            val = (is_d << 17) | (is_p << 16) | (sb << 12) | (pb << 8) | idx
            self.csr_write(0x12, 0, val)

    def configure_scheduler(
        self,
        *,
        spill_budget: int = 2,
        cost_hot: int = 2,
        cost_cold: int = 10,
        cost_conf: int = 28,
        lambda_init_q8: int = 64,
        lr_shift: int = 10,
        dual_bank_gdn: bool = False,
        async_gdn: bool = True,
        load_lambda: bool = True,
    ) -> None:
        w13 = ((spill_budget & 0x7) << 29) | ((cost_conf & 0xFF) << 16) | ((cost_cold & 0xFF) << 8) | (cost_hot & 0xFF)
        self.csr_write(0x13, 0, w13)
        w16 = (
            ((1 if load_lambda else 0) << 31)
            | ((1 if async_gdn else 0) << 29)
            | ((1 if dual_bank_gdn else 0) << 28)
            | ((lr_shift & 0xF) << 24)
            | (lambda_init_q8 & 0xFFFF)
        )
        self.csr_write(0x16, 0, w16)

    def configure_gdn_commit(self, k_acc: int, sram_rmw_beats: int) -> None:
        self.csr_write(0x17, 0, ((k_acc & 0x1F) << 16) | (sram_rmw_beats & 0xFFFF))

    def program_deltalog(self, alpha_q7: Sequence[int], u_q7: Sequence[int]) -> None:
        for i in range(min(16, len(alpha_q7))):
            val = ((i & 0xF) << 16) | ((int(u_q7[i]) & 0xFF) << 8) | (int(alpha_q7[i]) & 0xFF)
            self.csr_write(0x25, 0, val)

    def stream_w4a8_probe(
        self,
        *,
        clear_mask: bool,
        num_experts: int,
        chunks_per_expert: int,
        act_chunks_q8: Sequence[Sequence[int]],
        wgt_chunks_q4: Sequence[Sequence[Sequence[int]]],
        group_scales_q8: Sequence[Sequence[int]],
    ) -> Tuple[int, int]:
        cmd_start = (
            ((1 if clear_mask else 0) << 30)
            | (1 << 29)
            | ((chunks_per_expert & 0x3F) << 23)
            | ((num_experts & 0x1FF) << 14)
        )
        self.csr_write(0x22, 0, cmd_start)
        for e in range(num_experts):
            for c in range(chunks_per_expert):
                # Pack 16 x int8 into 4 x uint32
                for w in range(4):
                    wval = 0
                    for b in range(4):
                        wval |= (int(act_chunks_q8[c][w * 4 + b]) & 0xFF) << (8 * b)
                    self.csr_write(0x20, w, wval)
                # Pack 16 x int4 into 2 x uint32
                for w in range(2):
                    pval = 0
                    for n in range(8):
                        pval |= (int(wgt_chunks_q4[e][c][w * 8 + n]) & 0xF) << (4 * n)
                    self.csr_write(0x21, w, pval)
                sc = int(group_scales_q8[e][c]) & 0xFF
                cmd_st = (1 << 31) | ((chunks_per_expert & 0x3F) << 23) | ((num_experts & 0x1FF) << 14) | sc
                self.csr_write(0x22, 0, cmd_st)
        self.wait_idle(200_000)
        mask = 0
        for w in range(8):
            mask |= self.csr_read(0x32, w) << (32 * w)
        status = self.csr_read(0x30, 0)
        return mask, status

    def write_candidate_tier(
        self,
        *,
        tier: int,
        req_mask: int,
        exp_accept_q8: int,
        base_cost: int,
        extra_cold: int = 0,
        extra_conf: int = 0,
        enable: bool = True,
    ) -> None:
        words = _pack_u256_words8(req_mask)
        arr = (ctypes.c_uint32 * 8)(*words)
        self._lib.resispec_sim_batch_write_cand_tier(
            self._handle,
            int(tier) & 0x7,
            arr,
            int(exp_accept_q8) & 0xFFFF,
            int(base_cost) & 0xFFFF,
            int(extra_cold) & 0xFF,
            int(extra_conf) & 0xFF,
            1 if enable else 0,
        )

    def run_phase_a_draft_and_select_width(self, max_cycles: int = 2_000_000) -> Dict[str, int]:
        self.csr_write(0x26, 0, 0x01)
        self.wait_idle(max_cycles)
        r0 = self.csr_read(0x30, 0)
        r1 = self.csr_read(0x31, 0)
        return {
            "r0": r0,
            "r1": r1,
            "best_tier": (r0 >> 8) & 0x7,
            "best_hw_cost": (r0 >> 16) & 0xFFFF,
            "lambda_q8": r1 & 0xFFFF,
            "cong_mask": (r1 >> 16) & 0xFFFF,
            "tb_do_swap": (r0 >> 7) & 1,
        }

    def run_phase_b_verify_layers(
        self,
        layer_masks: Sequence[int],
        *,
        dense_base_cycles_first_layer: int,
        dense_wait_all_layers: bool = True,
    ) -> Dict[str, Any]:
        """Dispatch all MoE verification layers through the NMP Po2+Spill hardware arbiter."""
        n_layers = len(layer_masks)
        flat = (ctypes.c_uint32 * (n_layers * 8))()
        for l_idx, m in enumerate(layer_masks):
            w8 = _pack_u256_words8(m)
            for k in range(8):
                flat[l_idx * 8 + k] = w8[k]
        # Set dense base cycles (charged once on dense+kv or evenly split) before batch dispatch
        if dense_wait_all_layers:
            self.sim_cfg_write(1, dense_base_cycles_first_layer)
        self._lib.resispec_sim_run_n_layers_verify(self._handle, n_layers, flat, 1 if dense_wait_all_layers else 0)
        r3 = self.csr_read(0x33, 0)
        r4 = self.csr_read(0x34, 0)
        return {
            "last_layer_cycles": r3,
            "r4": r4,
            "hot_hits": r4 & 0x1FF,
            "cold_dispatched": (r4 >> 12) & 0x1FF,
            "max_bank_depth": (r4 >> 23) & 0x1F,
            "spilled_cnt": (r4 >> 29) & 0x7,
        }

    def run_phase_c_commit_round(
        self,
        *,
        actual_accepted: int,
        actual_cost_units: int,
        k_acc: int,
        sram_rmw_beats: int,
        max_cycles: int = 2_000_000,
    ) -> Dict[str, int]:
        self.configure_gdn_commit(k_acc, sram_rmw_beats)
        cmd = ((actual_cost_units & 0xFFFF) << 16) | ((actual_accepted & 0xFF) << 8) | 0x04
        self.csr_write(0x26, 0, cmd)
        self.wait_idle(max_cycles)
        r5 = self.csr_read(0x35, 0)
        r1 = self.csr_read(0x31, 0)
        return {
            "gdn_stat": r5,
            "gdn_commit_cycles": r5 & 0xFFFF,
            "gdn_commit_mode": (r5 >> 16) & 0x3,
            "lambda_q8_post": r1 & 0xFFFF,
        }

    def reset_pmu(self) -> None:
        self.csr_write(0x26, 0, 0x08)

    def read_pmu(self) -> Dict[str, int]:
        def _u64(addr: int) -> int:
            lo = self.csr_read(addr, 0)
            hi = self.csr_read(addr, 1)
            return lo | (hi << 32)

        return {
            "total_cycles": _u64(0x37),
            "gdn_hidden_cycles": _u64(0x38),
            "gdn_exposed_stall_cycles": _u64(0x39),
            "draft_cycles": self.csr_read(0x3A, 0),
            "verify_cycles": self.csr_read(0x3A, 1),
            "rounds_committed": self.csr_read(0x3B, 0),
            "ra_prism_cycles": self.csr_read(0x3B, 1),
            "gdn_stat": self.csr_read(0x35, 0),
            "gdn_sram_checksum": self.csr_read(0x36, 0),
            "dbg_sram_word0_bank0": int(self._lib.resispec_sim_get_dbg_sram0(self._handle)),
        }
