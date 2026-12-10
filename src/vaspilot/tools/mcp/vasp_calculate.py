import os
import time
import subprocess
import shutil
from pymatgen.core import Element, Structure
from pymatgen.io.vasp import VaspInput, Vasprun, Kpoints, Poscar, Chgcar, Potcar, Outcar
from pymatgen.electronic_structure.bandstructure import BandStructure, BandStructureSymmLine
import math
import pathlib
from typing import Optional, Dict, Any, Union
import numpy as np
from mcp.server.fastmcp import Context


def _submit_slurm_job(calc_type: str, calculate_path: str, 
                     attachment_path: Optional[str] = None) -> Dict[str, Any]:
    """
    通用的SLURM任务提交方法
    
    参数:
        calculation_id: 计算ID
        calc_type: 计算类型 ("relaxation", "scf", "nscf")
        calculate_path: 计算路径
        attachment_path: 附件路径，包含SLURM脚本等文件
        
    返回:
        Dict包含slurm_id、calc_type、calculate_path、success、error、status等信息
    """
    try:
        # 如果指定了附件路径，复制附件文件到计算目录
        if attachment_path is not None and os.path.exists(attachment_path):
            # 复制附件目录下的所有文件到计算目录
            for file_name in os.listdir(attachment_path):
                src_file = os.path.join(attachment_path, file_name)
                dst_file = os.path.join(calculate_path, file_name)
                if os.path.isfile(src_file):
                    shutil.copy2(src_file, dst_file)
        
        # 查找SLURM脚本文件
        slurm_script_path = None
        for script_name in ['submit.sh', 'run.sh', 'slurm.sh']:
            script_path = os.path.join(calculate_path, script_name)
            if os.path.exists(script_path):
                slurm_script_path = script_path
                break
        
        if slurm_script_path is None:
            return {
                "slurm_id": None,
                "calc_type": calc_type,
                "calculate_path": calculate_path,
                "success": False,
                "error": "No SLURM script found (submit.sh, run.sh, or job.sh)",
                "status": "failed"
            }
        
        # 提交SLURM任务
        result = subprocess.run(['sbatch', slurm_script_path], 
                              capture_output=True, text=True, cwd=calculate_path)
        
        if result.returncode == 0:
            # 从sbatch输出中提取任务ID
            slurm_id = result.stdout.strip().split()[-1]
            
            return {
                "slurm_id": slurm_id,
                "calc_type": calc_type,
                "calculate_path": calculate_path,
                "success": True,
                "error": None,
                "status": "submitted"
            }
        else:
            return {
                "slurm_id": None,
                "calc_type": calc_type,
                "calculate_path": calculate_path,
                "success": False,
                "error": result.stderr,
                "status": "failed"
            }
            
    except Exception as e:
        return {
            "slurm_id": None,
            "calc_type": calc_type,
            "calculate_path": calculate_path,
            "success": False,
            "error": str(e),
            "status": "failed"
        }


def resolve_calc_dir(work_dir: str, calculation_id: str, subdir: str,
                     output_dir: Optional[str] = None) -> str:
    """
    返回计算目录（结尾带 /）：默认 work_dir/<calculation_id>/<subdir>/，
    指定 output_dir 时为 output_dir/<subdir>/。

    output_dir 必须是绝对路径；目标目录已存在且非空时报错，避免覆盖已有计算。
    参数不合法时抛出 ValueError。
    """
    if output_dir is None:
        base = os.path.abspath(os.path.join(work_dir, calculation_id))
    else:
        output_dir = os.path.expanduser(str(output_dir).strip())
        if not output_dir or not os.path.isabs(output_dir):
            raise ValueError(f"output_dir must be an absolute path, got {output_dir!r}")
        base = os.path.normpath(output_dir)
        if os.path.exists(base) and not os.path.isdir(base):
            raise ValueError(f"output_dir {base} exists and is not a directory")
    calc_dir = os.path.join(base, subdir)
    if output_dir is not None and os.path.isdir(calc_dir) and os.listdir(calc_dir):
        raise ValueError(f"{calc_dir} already exists and is not empty; choose another output_dir "
                         f"so an earlier calculation is not overwritten")
    return calc_dir + "/"


def vasp_relaxation(calculation_id: str, work_dir: str, struct: Structure, 
                   kpoints: Kpoints, incar_dict: dict, attachment_path: Optional[str] = None, potcar_map: Optional[Dict] = None,
                   output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    提交VASP结构优化计算任务
    
    参数:
        calculation_id: 计算ID
        work_dir: 工作目录
        struct: 晶体结构
        kpoints: K点设置
        incar_dict: 额外的INCAR参数，会与默认设置合并。除非用户指定，不要擅自修改。
        attachment_path: 附件路径，包含SLURM脚本等文件
        output_dir: 可选，计算输出的上层目录（绝对路径）；为 None 时使用 work_dir/<calculation_id>
        
    返回:
        Dict包含slurm_id、calc_type、calculate_path、success、error、status等信息
    """
    if potcar_map is None:
        potcar_map = {}
    # 创建VASP输入文件
    # 手动获取元素列表，确保顺序与POSCAR一致
    poscar = Poscar(struct)
    unique_species = []
    for species in poscar.structure.species:
        species: Element
        if unique_species:
            if species.symbol != unique_species[-1]:
                if species.symbol not in potcar_map:
                    potcar_map[species.symbol] = species.symbol
                unique_species.append(species.symbol)
        else:
            if species.symbol not in potcar_map:
                potcar_map[species.symbol] = species.symbol
            unique_species.append(species.symbol)
    potcar_symbols = []
    for symbol in unique_species:
        potcar_symbols.append(potcar_map[symbol])

    vasp_input = VaspInput(
        poscar=poscar,
        incar=incar_dict,
        kpoints=kpoints,
        potcar=Potcar(potcar_symbols)
    )
    
    # 准备结构优化目录
    rlx_dir = resolve_calc_dir(work_dir, calculation_id, "rlx", output_dir)
    os.makedirs(rlx_dir, exist_ok=True)
    vasp_input.write_input(rlx_dir)
    
    # 提交SLURM任务
    return _submit_slurm_job("relaxation", rlx_dir, attachment_path)


def vasp_scf(calculation_id: str, work_dir: str, struct: Structure, 
            kpoints: Kpoints, incar_dict: dict, chgcar_path: Optional[str] = None, 
            wavecar_path: Optional[str] = None, attachment_path: Optional[str] = None, potcar_map: Optional[Dict] = None,
            output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    提交VASP自洽场计算任务
    
    参数:
        calculation_id: 计算ID
        work_dir: 工作目录
        struct: 晶体结构
        kpoints: K点设置
        incar_dict: 额外的INCAR参数，会与默认设置合并。除非用户指定，不要擅自修改。
        chgcar_path: CHGCAR文件路径
        wavecar_path: WAVECAR文件路径
        attachment_path: 附件路径，包含SLURM脚本等文件
        output_dir: 可选，计算输出的上层目录（绝对路径）；为 None 时使用 work_dir/<calculation_id>
        
    返回:
        Dict包含slurm_id、calc_type、calculate_path、success、error、status等信息
    """
    if potcar_map is None:
        potcar_map = {}
    # 创建VASP输入文件
    # 手动获取元素列表，确保顺序与POSCAR一致
    poscar = Poscar(struct)
    unique_species = []
    for species in poscar.structure.species:
        species: Element
        if unique_species:
            if species.symbol != unique_species[-1]:
                if species.symbol not in potcar_map:
                    potcar_map[species.symbol] = species.symbol
                unique_species.append(species.symbol)
        else:
            if species.symbol not in potcar_map:
                potcar_map[species.symbol] = species.symbol
            unique_species.append(species.symbol)
    potcar_symbols = []
    for symbol in unique_species:
        potcar_symbols.append(potcar_map[symbol])

    vasp_input = VaspInput(
        poscar=poscar,
        incar=incar_dict,
        kpoints=kpoints,
        potcar=Potcar(potcar_symbols)
    )

    # 准备自洽场计算目录
    scf_dir = resolve_calc_dir(work_dir, calculation_id, "scf", output_dir)
    os.makedirs(scf_dir, exist_ok=True)
    vasp_input.write_input(scf_dir)
    
    # 复制相关文件
    if chgcar_path is not None and os.path.exists(chgcar_path):
        shutil.copy2(chgcar_path, os.path.join(scf_dir, "CHGCAR"))
    if wavecar_path is not None and os.path.exists(wavecar_path):
        shutil.copy2(wavecar_path, os.path.join(scf_dir, "WAVECAR"))
    
    # 提交SLURM任务
    return _submit_slurm_job("scf", scf_dir, attachment_path)


def vasp_nscf(calculation_id: str, work_dir: str, struct: Structure, 
             kpoints: Kpoints, incar_dict: dict, chgcar_path: str, 
             wavecar_path: Optional[str] = None, attachment_path: Optional[str] = None, 
             potcar_map: Optional[Dict] = None, calc_type: str = "nscf",
             subdir: str = "band", output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    提交VASP非自洽场计算任务（能带计算）；calc_type="hse_bands"、subdir="hse_band" 时用于混成泛函能带
    
    参数:
        calculation_id: 计算ID
        work_dir: 工作目录
        struct: 晶体结构
        kpoints: K点设置
        incar_dict: 额外的INCAR参数，会与默认设置合并。除非用户指定，不要擅自修改。
        chgcar_path: CHGCAR文件路径
        wavecar_path: WAVECAR文件路径
        attachment_path: 附件路径，包含SLURM脚本等文件
        output_dir: 可选，计算输出的上层目录（绝对路径）；为 None 时使用 work_dir/<calculation_id>
        potcar_map: POTCAR映射字典
        
    返回:
        Dict包含slurm_id、calc_type、calculate_path、success、error、status等信息
    """
    if potcar_map is None:
        potcar_map = {}
    # 创建VASP输入文件
    # 手动获取元素列表，确保顺序与POSCAR一致
    poscar = Poscar(struct)
    unique_species = []
    for species in poscar.structure.species:
        species: Element
        if unique_species:
            if species.symbol != unique_species[-1]:
                if species.symbol not in potcar_map:
                    potcar_map[species.symbol] = species.symbol
                unique_species.append(species.symbol)
        else:
            if species.symbol not in potcar_map:
                potcar_map[species.symbol] = species.symbol
            unique_species.append(species.symbol)
    potcar_symbols = []
    for symbol in unique_species:
        potcar_symbols.append(potcar_map[symbol])

    vasp_input = VaspInput(
        poscar=poscar,
        incar=incar_dict,
        kpoints=kpoints,
        potcar=Potcar(potcar_symbols)
    )
    
    # 准备能带计算目录
    band_dir = resolve_calc_dir(work_dir, calculation_id, subdir, output_dir)
    os.makedirs(band_dir, exist_ok=True)
    vasp_input.write_input(band_dir)
    
    # 复制相关文件
    if os.path.exists(chgcar_path):
        shutil.copy2(chgcar_path, os.path.join(band_dir, "CHGCAR"))
    if wavecar_path is not None and os.path.exists(wavecar_path):
        shutil.copy2(wavecar_path, os.path.join(band_dir, "WAVECAR"))
    
    # 提交SLURM任务
    return _submit_slurm_job(calc_type, band_dir, attachment_path)


def check_status(calc_dict: dict[str, dict[str, Any]]) -> Dict[str, Any]:
    """
    检查SLURM任务状态并返回计算结果
    
    参数:
        calc_dict: {calc_id: {"slurm_id": slurm_id, "calc_type": calc_type, "calculate_path": calculate_path, "status": status}}
        
    返回:
        Dict包含每个任务的状态和结果
    """
    
    for calc_id, job_info in calc_dict.items():
        try:
            slurm_id = job_info.get("slurm_id")
            calc_type = job_info.get("calc_type")
            calculate_path = job_info.get("calculate_path")
            if not slurm_id:
                raise ValueError("record has no slurm_id (submission may have failed)")

            # 检查SLURM任务状态（%T 输出 PENDING、RUNNING 等状态名）
            result = subprocess.run(['squeue', '-j', slurm_id, '--noheader', '-o', '%T'],
                                  capture_output=True, text=True)
            
            if result.returncode == 0 and result.stdout.strip():
                # 任务仍在队列中：区分排队和运行
                squeue_state = result.stdout.strip().split('\n')[0].strip().upper()
                job_status = "pending" if squeue_state == "PENDING" else "running"
                job_result = {}
            else:
                # 任务已完成，检查是否成功
                sacct_result = subprocess.run(['sacct', '-j', slurm_id, '--format=State', '--noheader'], 
                                            capture_output=True, text=True)
                
                if sacct_result.returncode == 0:
                    state = sacct_result.stdout.strip().split('\n')[0].strip()
                    if 'COMPLETED' in state:
                        # 读取计算结果；状态可能是 completed、not_converged 或 failed（结果读不出来）
                        job_result = _read_calculation_result(calc_type, calculate_path)
                        job_status = job_result.pop("status", "completed")
                    elif 'FAILED' in state:
                        err_str = """ -----------------------------------------------------------------------------
|                                                                             |
|     EEEEEEE  RRRRRR   RRRRRR   OOOOOOO  RRRRRR      ###     ###     ###     |
|     E        R     R  R     R  O     O  R     R     ###     ###     ###     |
|     E        R     R  R     R  O     O  R     R     ###     ###     ###     |
|     EEEEE    RRRRRR   RRRRRR   O     O  RRRRRR       #       #       #      |
|     E        R   R    R   R    O     O  R   R                               |
|     E        R    R   R    R   O     O  R    R      ###     ###     ###     |
|     EEEEEEE  R     R  R     R  OOOOOOO  R     R     ###     ###     ###     |"""
                        try:
                            if os.path.exists(os.path.join(calculate_path, "log")):
                                with open(os.path.join(calculate_path, "log"), "r") as f:
                                    log_content = f.read().split(err_str)[1]

                            else:
                                with open(os.path.join(calculate_path, "OUTCAR"), "r") as f:
                                    log_content = f.read().split(err_str)[1]
                        except:
                            log_content = f" SLURM job failed without any error message"
                        job_status = "failed"
                        job_result = {"error": f"{log_content}"}
                    elif state == "TIMEOUT":
                        job_status = "timeout"
                        job_result = {"error": f"SLURM job timed out"}
                    elif state.startswith("CANCELLED"):
                        # sacct 显示为 "CANCELLED by <uid>"，统一成 wait_calc_tool 认得的 "cancelled"
                        job_status = "cancelled"
                        job_result = {"error": f"SLURM job was cancelled ({state})"}
                    else:
                        job_status = state.lower()
                        job_result = {"error": f"SLURM job exited with state: {state}"}
                else:
                    job_status = "unknown"
                    job_result = {"error": "Cannot determine job status"}
            
            # 清除上一次检查留下的错误信息
            job_result.setdefault("error", None)
            calc_dict[calc_id].update(job_result)
            calc_dict[calc_id]["status"] = job_status
            
        except Exception as e:
            # 保留原记录的其他字段（soc、incar_tags、restart_id、k点设置等），只更新状态和错误信息
            calc_dict[calc_id]["status"] = "error"
            calc_dict[calc_id]["error"] = f"Status check failed: {e}"
    
    return calc_dict


def _convergence_status(vasprun: Vasprun, check_ionic: bool, hint: str) -> Dict[str, Any]:
    """检查电子步（以及离子步）是否收敛，返回 status 和 error 字段"""
    problems = []
    if not vasprun.converged_electronic:
        problems.append(f"electronic SCF did not converge within NELM={vasprun.parameters.get('NELM')} "
                        f"steps in the final ionic step")
    if check_ionic and not vasprun.converged_ionic:
        problems.append(f"ionic relaxation did not reach EDIFFG={vasprun.parameters.get('EDIFFG')} "
                        f"within NSW={vasprun.parameters.get('NSW')} steps")
    if not problems:
        return {"status": "completed", "error": None}
    return {"status": "not_converged", "error": "Not converged: " + "; ".join(problems) + ". " + hint}


def _total_magnetization(calculate_path: str) -> Optional[float]:
    """从 OSZICAR 最后一个离子步读取总磁矩（μB）。

    非自旋极化计算没有 mag= 字段，返回 None；SOC（非共线）计算返回磁矩矢量的大小。
    """
    try:
        with open(os.path.join(calculate_path, "OSZICAR"), "r") as f:
            lines = [line for line in f if "F=" in line and "mag=" in line]
        if not lines:
            return None
        values = [float(x) for x in lines[-1].split("mag=")[1].split()]
        if len(values) == 1:
            return values[0]
        return float(np.linalg.norm(values))
    except Exception:
        return None


def _read_calculation_result(calc_type: str, calculate_path: str) -> Dict[str, Any]:
    """
    根据计算类型读取计算结果

    返回的 status 为 completed、not_converged（读取成功但未收敛）或 failed（结果读不出来）。
    """
    try:
        if calc_type == "relaxation":
            # 读取结构优化结果
            vasprun = Vasprun(os.path.join(calculate_path, "vasprun.xml"))
            contcar = Poscar.from_file(os.path.join(calculate_path, "CONTCAR"))

            return {
                "structure": contcar.structure,
                "total_energy": vasprun.final_energy,
                "max_force": np.max(np.linalg.norm(vasprun.ionic_steps[-1]['forces'], axis=1)),
                "stress": vasprun.ionic_steps[-1]['stress'],
                "ionic_steps": len(vasprun.ionic_steps),
                "total_magnetization": _total_magnetization(calculate_path),
                **_convergence_status(vasprun, True, (
                    f"To continue relaxing, submit vasp_relaxation with structure_path="
                    f"{os.path.join(calculate_path, 'CONTCAR')}.")),
            }

        elif calc_type == "scf":
            # 读取自洽场计算结果
            vasprun = Vasprun(os.path.join(calculate_path, "vasprun.xml"))
            bs = vasprun.get_band_structure()

            return {
                "structure": vasprun.final_structure,
                "total_energy": vasprun.final_energy,
                "efermi": vasprun.efermi,
                "band_gap": bs.get_band_gap(),
                "dos": vasprun.complete_dos,
                "eigen_values": vasprun.eigenvalues,
                "is_metal": bs.is_metal(),
                "total_magnetization": _total_magnetization(calculate_path),
                **_convergence_status(vasprun, False, (
                    "Its charge density is unreliable; rerun the SCF (e.g. larger NELM, "
                    "different ALGO or mixing) before using it.")),
            }

        elif calc_type == "nscf":
            # 读取能带计算结果
            vasprun = Vasprun(os.path.join(calculate_path, "vasprun.xml"))
            bs = vasprun.get_band_structure()

            return {
                "structure": vasprun.final_structure,
                "band_structure": bs,
                "efermi": vasprun.efermi,
                "dos": vasprun.complete_dos,
                "eigenvalues": vasprun.eigenvalues,
                "is_metal": bs.is_metal(),
                "band_gap": bs.get_band_gap(),
                "cbm": bs.get_cbm(),
                "vbm": bs.get_vbm(),
                **_convergence_status(vasprun, False, (
                    "The eigenvalues may be inaccurate; rerun with a larger NELM.")),
            }
        elif calc_type == "hse_bands":
            # 混成泛函能带：只取权重为 0 的路径 k 点组成能带（pymatgen 的 hybrid 模式）
            vasprun = Vasprun(os.path.join(calculate_path, "vasprun.xml"))
            bs = vasprun.get_band_structure(
                kpoints_filename=os.path.join(calculate_path, "KPOINTS"), line_mode=True)

            return {
                "structure": vasprun.final_structure,
                "band_structure": bs,
                "total_energy": vasprun.final_energy,
                "efermi": vasprun.efermi,
                "dos": vasprun.complete_dos,
                "eigenvalues": vasprun.eigenvalues,
                "is_metal": bs.is_metal(),
                "band_gap": bs.get_band_gap(),
                "cbm": bs.get_cbm(),
                "vbm": bs.get_vbm(),
                "total_magnetization": _total_magnetization(calculate_path),
                **_convergence_status(vasprun, False, (
                    "The hybrid-functional SCF did not converge; rerun with a larger NELM "
                    "or a different ALGO.")),
            }
        else:
            return {
                "status": "failed",
                "error": f"Unknown calculation type: {calc_type}"
            }

    except Exception as e:
        # Slurm 显示 COMPLETED，但结果读不出来（例如 VASP 中途崩溃、vasprun.xml 不完整）
        return {
            "status": "failed",
            "error": f"Slurm job completed but its results could not be read: {e}"
        }

def cancel_slurm_job(slurm_id: str) -> Dict[str, Any]:
    """
    取消SLURM任务
    """
    try:
        subprocess.run(['scancel', slurm_id], capture_output=True, text=True)
        return {"success": True, "message": f"SLURM job {slurm_id} cancelled"}
    except Exception as e:
        return {"success": False, "error": str(e)}