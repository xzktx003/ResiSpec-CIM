#!/usr/bin/env python3
"""Provision isolated local open-source ASIC/RTL/FPGA EDA toolchains (.eda_tools/)
and real multi-node PDKs (hw_pdk/nangate45, hw_pdk/sky130hd, hw_pdk/asap7).

Note: Keeps host HTTPS_PROXY active for conda & GitHub raw downloads.
Strictly enforces zero GPU impact (CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations

import gzip
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
EDA_ROOT = ROOT / ".eda_tools"
BIN_DIR = EDA_ROOT / "bin"
PDK_ROOT = ROOT / "hw_pdk"
CONDA_BIN = "./local_env"

ORFS_RAW = "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms"

PDK_DOWNLOADS: Dict[str, str] = {
    # NanGate 45nm (FreePDK45)
    "nangate45/NangateOpenCellLibrary_typical.lib": f"{ORFS_RAW}/nangate45/lib/NangateOpenCellLibrary_typical.lib",
    "nangate45/NangateOpenCellLibrary.tech.lef": f"{ORFS_RAW}/nangate45/lef/NangateOpenCellLibrary.tech.lef",
    "nangate45/NangateOpenCellLibrary.macro.mod.lef": f"{ORFS_RAW}/nangate45/lef/NangateOpenCellLibrary.macro.mod.lef",
    "nangate45/NangateOpenCellLibrary.gds": f"{ORFS_RAW}/nangate45/gds/NangateOpenCellLibrary.gds",
    "nangate45/FreePDK45.lyp": f"{ORFS_RAW}/nangate45/FreePDK45.lyp",
    "nangate45/make_tracks.tcl": f"{ORFS_RAW}/nangate45/make_tracks.tcl",
    "nangate45/fastroute.tcl": f"{ORFS_RAW}/nangate45/fastroute.tcl",
    "nangate45/tapcell.tcl": f"{ORFS_RAW}/nangate45/tapcell.tcl",
    "nangate45/setRC.tcl": f"{ORFS_RAW}/nangate45/setRC.tcl",
    "nangate45/cells_latch.v": f"{ORFS_RAW}/nangate45/cells_latch.v",
    # Sky130HD 130nm
    "sky130hd/sky130_fd_sc_hd__tt_025C_1v80.lib": f"{ORFS_RAW}/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
    # ASAP7 7nm RVt TT NLDM split libraries
    "asap7/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz": f"{ORFS_RAW}/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz",
    "asap7/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz": f"{ORFS_RAW}/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz",
    "asap7/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz": f"{ORFS_RAW}/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz",
    "asap7/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz": f"{ORFS_RAW}/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz",
    "asap7/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib": f"{ORFS_RAW}/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
}


def run_cmd(cmd: List[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def ensure_conda_prefix(
    env_dir: Path,
    channels: List[str],
    packages: List[str],
    test_rel: str,
    use_libmamba: bool = False,
) -> None:
    if (env_dir / test_rel).exists():
        print(f"[skip] {env_dir} already provisioned ({test_rel} exists)", flush=True)
        return
    if env_dir.exists():
        shutil.rmtree(env_dir)
    cmd = [CONDA_BIN, "create", "-y"]
    if use_libmamba:
        cmd.append("--solver=libmamba")
    cmd.extend(["-p", str(env_dir)])
    for ch in channels:
        cmd.extend(["-c", ch])
    cmd.append("--override-channels")
    cmd.extend(packages)
    run_cmd(cmd)


def write_wrapper(name: str, target_env: Path, binary_name: str, extra_path_dir: Path | None = None) -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    wp = BIN_DIR / name
    extra_export = f'export PATH="{extra_path_dir}:$PATH"\n' if extra_path_dir else ""
    body = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'export PATH="{target_env}/bin:$PATH"\n'
        f"{extra_export}"
        f'export LD_LIBRARY_PATH="{target_env}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"\n'
        f'exec "{target_env}/bin/{binary_name}" "$@"\n'
    )
    wp.write_text(body, encoding="utf-8")
    wp.chmod(wp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def download_pdks() -> None:
    for rel, url in PDK_DOWNLOADS.items():
        dst = PDK_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 100:
            print(f"[skip] {dst} ({dst.stat().st_size} bytes)")
        else:
            run_cmd(["curl", "-fsSL", url, "-o", str(dst)])
        if dst.suffix == ".gz":
            unz = dst.with_suffix("")
            if not unz.exists() or unz.stat().st_size < 100:
                with gzip.open(dst, "rb") as fin:
                    unz.write_bytes(fin.read())


def merge_asap7_liberty() -> None:
    """Merge ASAP7 7nm RVT TT NLDM split libraries into one valid Liberty file for Yosys/OpenSTA."""
    asap_dir = PDK_ROOT / "asap7"
    out_lib = asap_dir / "asap7_rvt_tt_merged.lib"
    src_files = [
        asap_dir / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
        asap_dir / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
        asap_dir / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
        asap_dir / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
        asap_dir / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib",
    ]
    first_txt = src_files[0].read_text(encoding="utf-8", errors="replace")
    # Locate the first cell(...) inside the first file to take its complete library header
    m_cell0 = re.search(r"^\s*cell\s*\(", first_txt, flags=re.M)
    if not m_cell0:
        raise RuntimeError(f"Could not find first cell() block in {src_files[0]}")
    header = first_txt[: m_cell0.start()]
    # Strip trailing closing brace of each file and concatenate all cell (...) blocks
    bodies: List[str] = []
    for p in src_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        mc = re.search(r"^\s*cell\s*\(", txt, flags=re.M)
        if not mc:
            continue
        tail = txt[mc.start() :]
        last_brace = tail.rfind("}")
        if last_brace != -1:
            tail = tail[:last_brace]
        bodies.append(f"\n  /* Merged from {p.name} */\n" + tail.rstrip() + "\n")

    merged = header + "".join(bodies) + "\n}\n"
    out_lib.write_text(merged, encoding="utf-8")
    cell_count = len(re.findall(r"^\s*cell\s*\(", merged, flags=re.M))
    print(f"[merged] {out_lib} ({cell_count} std cells, {out_lib.stat().st_size} bytes)")


def main() -> None:
    EDA_ROOT.mkdir(parents=True, exist_ok=True)
    PDK_ROOT.mkdir(parents=True, exist_ok=True)

    sim_env = EDA_ROOT / "sim_env"
    openroad_env = EDA_ROOT / "openroad_env"

    ensure_conda_prefix(
        sim_env,
        ["conda-forge"],
        ["python=3.13", "verilator", "iverilog", "gdstk", "numpy", "matplotlib"],
        "bin/verilator",
    )
    if not (sim_env / "bin/yowasp-nextpnr-ecp5").exists():
        run_cmd([
            "./local_env", "pip", "install",
            "--python", str(sim_env / "bin/python"), "yowasp-nextpnr-ecp5",
        ])

    ensure_conda_prefix(
        openroad_env,
        ["litex-hub", "conda-forge"],
        ["python=3.7", "openroad=2.0_3175*"],
        "bin/openroad",
        use_libmamba=True,
    )

    write_wrapper("verilator", sim_env, "verilator")
    write_wrapper("iverilog", sim_env, "iverilog")
    write_wrapper("vvp", sim_env, "vvp")
    write_wrapper("python_gds", sim_env, "python")
    write_wrapper("nextpnr-ecp5", sim_env, "yowasp-nextpnr-ecp5")
    write_wrapper("ecppack", sim_env, "yowasp-ecppack")
    write_wrapper("openroad", openroad_env, "openroad")

    download_pdks()
    merge_asap7_liberty()

    # Smoke verify all 5 tools
    run_cmd([str(BIN_DIR / "verilator"), "--version"])
    run_cmd([str(BIN_DIR / "iverilog"), "-V"])
    run_cmd([str(BIN_DIR / "openroad"), "-version"])
    run_cmd([str(BIN_DIR / "nextpnr-ecp5"), "--version"])
    run_cmd([str(BIN_DIR / "python_gds"), "-c", "import gdstk; print('gdstk', gdstk.__version__)"])


if __name__ == "__main__":
    main()
