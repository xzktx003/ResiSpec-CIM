#!/usr/bin/env python3
"""Compile resispec_full_system_sim_top + C ABI wrapper into build/verilator/libresispec_soc.so."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
VERILATOR_BIN = ROOT / ".eda_tools/bin/verilator"
BUILD_DIR = ROOT / "build/verilator"
OBJ_DIR = BUILD_DIR / "obj_dir"
SO_OUT = BUILD_DIR / "libresispec_soc.so"

RTL_FILES = [
    ROOT / "rtl/ra_prism_v5_ctrl.v",
    ROOT / "rtl/gdn_rankk_commit_v5.v",
    ROOT / "rtl/w4a8_probe_top8_v5.v",
    ROOT / "rtl/nmp_po2_spill_arbiter_v5.v",
    ROOT / "rtl/resispec_soc_top_v5.v",
    ROOT / "rtl/resispec_full_system_sim_top.v",
]
CPP_API = ROOT / "rtl/csrc/resispec_verilator_capi.cpp"


def find_cxx() -> str:
    sim_gxx = ROOT / ".eda_tools/sim_env/bin/x86_64-conda-linux-gnu-g++"
    if sim_gxx.exists():
        return str(sim_gxx)
    for cand in ["g++", "clang++", "/usr/bin/g++"]:
        w = shutil.which(cand)
        if w:
            return w
    raise RuntimeError("No C++ compiler found")


def main() -> None:
    if not VERILATOR_BIN.exists():
        raise FileNotFoundError(f"Verilator wrapper not found at {VERILATOR_BIN}; run setup_local_eda_and_pdks.py first.")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if OBJ_DIR.exists():
        shutil.rmtree(OBJ_DIR)

    cxx = find_cxx()
    cmd_v = [
        str(VERILATOR_BIN),
        "--cc",
        "--trace",
        "-O3",
        "-Wno-fatal",
        "--top-module",
        "resispec_full_system_sim_top",
        "--Mdir",
        str(OBJ_DIR),
        "-CFLAGS",
        "-fPIC -O3",
        *[str(p) for p in RTL_FILES],
        str(CPP_API),
    ]
    print("+", " ".join(cmd_v), flush=True)
    subprocess.run(cmd_v, cwd=str(ROOT), check=True)

    # Locate verilator include directory from sim_env
    verilator_root = ROOT / ".eda_tools/sim_env/share/verilator"
    v_inc = verilator_root / "include"
    v_vlt = v_inc / "vltstd"

    # Build static lib from Verilator makefile using -fPIC (add sim_env/bin to PATH for conda C++ compiler)
    mk_env = os.environ.copy()
    mk_env["PATH"] = f"{ROOT / '.eda_tools/sim_env/bin'}:{mk_env.get('PATH', '')}"
    mk_env["LD_LIBRARY_PATH"] = f"{ROOT / '.eda_tools/sim_env/lib'}:{mk_env.get('LD_LIBRARY_PATH', '')}"
    mk_env["CXX"] = cxx
    mk_cmd = [
        "make",
        "-C",
        str(OBJ_DIR),
        "-f",
        "Vresispec_full_system_sim_top.mk",
        "-j16",
        f"VERILATOR_ROOT={verilator_root}",
        f"CXX={cxx}",
        f"LINK={cxx}",
        "OPT=-O3 -fPIC",
    ]
    print("+", " ".join(mk_cmd), flush=True)
    subprocess.run(mk_cmd, cwd=str(ROOT), env=mk_env, check=True)

    # Link strictly from compiled object files in OBJ_DIR (which already includes
    # resispec_verilator_capi.o, Vresispec*, and verilated*.o) without duplicate archives!
    o_files = sorted(p for p in OBJ_DIR.glob("*.o") if "main" not in p.name.lower())
    has_capi = any("resispec_verilator_capi" in o.name for o in o_files)
    if not has_capi:
        obj_capi = BUILD_DIR / "resispec_verilator_capi.o"
        compile_capi = [
            cxx,
            "-O3",
            "-fPIC",
            "-std=c++17",
            f"-I{OBJ_DIR}",
            f"-I{v_inc}",
            f"-I{v_vlt}",
            "-c",
            str(CPP_API),
            "-o",
            str(obj_capi),
        ]
        print("+", " ".join(compile_capi), flush=True)
        subprocess.run(compile_capi, cwd=str(ROOT), env=mk_env, check=True)
        o_files.append(obj_capi)

    link_cmd = [
        cxx,
        "-shared",
        "-o",
        str(SO_OUT),
        *[str(o) for o in o_files],
        "-lpthread",
    ]
    print("+", " ".join(link_cmd), flush=True)
    subprocess.run(link_cmd, cwd=str(ROOT), env=mk_env, check=True)
    print(f"[built] {SO_OUT} ({SO_OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
