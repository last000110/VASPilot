import os
import sys
import json
import shutil
import tempfile
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from . import python_plot
import uuid
from fastmcp import FastMCP, Context
from pymatgen.core import Structure
from pymatgen.io.vasp import Kpoints
import yaml
import math
import numpy as np
import pickle
from .vasp_calculate import vasp_relaxation, vasp_scf, vasp_nscf, check_status, cancel_slurm_job, resolve_calc_dir
from .struct_tools import search_materials_project, analyze_crystal_structure, create_crystal_structure, make_supercell, rotate_structure, symmetrize_structure, scale_structure
from pydantic import BaseModel, Field
from .sqlite_database import VaspCalculationDB
from .kpoints_utils import uniform_kpoints, line_kpoints, hse_band_kpoints
from .spin_utils import resolve_moments, spin_incar, record_soc, record_spin, effective_spin
def main(config_path: str = None, port: int = 8933, host: str = "0.0.0.0"):
    
    # 加载配置文件
    if config_path is None:
        current_dir = Path(__file__).parent
        project_root = current_dir.parent.parent.parent.parent
        config_path = f"{project_root}/configs/mcp_config.yaml"
    
    with open(config_path, "r") as f:
        settings = yaml.safe_load(f)

    db_path = settings['db_path']
    attachment_path = settings['attachment_path']
    mp_api_key = settings['mp_api_key']
    structure_path = settings['structure_path']

    # 初始化SQLite数据库
    db = VaspCalculationDB(db_path=db_path)

    mcp = FastMCP("VASP Agent", port=port, host=host, stateless_http=True)

    def write_record(calculation_id: str, data: dict):
        """写入计算记录到SQLite数据库"""
        db.write_record(calculation_id, data)
        return

    def read_record(calculation_id: str):
        """从SQLite数据库读取计算记录"""
        return db.read_record(calculation_id)

    async def load_restart_record(restart_id: str):
        """读取前序计算记录，用作 restart。

        记录里还没有结构时（任务结束后没人调用过 check_calculation_status），
        先查询一次 Slurm 状态并读取结果；任务未完成或失败时返回明确的错误信息。
        返回 (record, None) 或 (None, error_message)。
        """
        record = read_record(restart_id)
        if record is None:
            return None, f"Restart record {restart_id} not found"
        if record.get('status') == "not_converged":
            return None, (f"Restart calculation {restart_id} did not converge and cannot be used as restart_id. "
                          f"{record.get('error') or ''}").strip()
        if record.get('structure') is not None:
            return record, None
        if not record.get('slurm_id') or not record.get('calculate_path'):
            return None, f"Restart record {restart_id} has no structure and no Slurm job to check"

        # check_status 调用 squeue/sacct，放到线程里执行，避免阻塞事件循环
        updated = (await asyncio.to_thread(check_status, {restart_id: dict(record)}))[restart_id]
        status = updated.get('status')
        # check_status 出现异常时会丢掉记录里的其他字段，此时不写回
        if status not in ("error", "unknown"):
            write_record(restart_id, updated)
        if status == "completed" and updated.get('structure') is not None:
            return updated, None
        if status in ("running", "submitted", "pending"):
            return None, (f"Restart calculation {restart_id} (Slurm job {record.get('slurm_id')}) is still {status}; "
                          f"wait until it completes (check with check_calculation_status) before using it as restart_id.")
        detail = str(updated.get('error') or "no result could be read").strip()
        if len(detail) > 500:
            detail = detail[:500] + "..."
        return None, (f"Restart calculation {restart_id} cannot be used: status {status}. {detail}")

    def restart_mismatch(restart_record: dict, soc: bool, spin: bool) -> Optional[str]:
        """前序计算与本次计算的 SOC/自旋设置不一致时返回说明，一致时返回 None"""
        prev_soc, prev_spin = record_soc(restart_record), record_spin(restart_record)
        if prev_soc == bool(soc) and prev_spin == bool(spin):
            return None
        return (f"the restart calculation has soc={prev_soc}, spin_polarized={prev_spin}, "
                f"but this one has soc={bool(soc)}, spin_polarized={bool(spin)}")

    def extract_calculation_data(calculation_ids: List[str]) -> Dict[str, Any]:
        """从计算记录中提取数据"""
        data = {}
        for calc_id in calculation_ids:
            record = read_record(calc_id)
            if record is not None:
                data[calc_id] = record
            else:
                data[calc_id] = None
        return data

    def extract_llm_friendly_result(data: Dict[str, Any]) -> Dict[str, Any]:
        llm_friendly_result = {}
        llm_friendly_result = {
            "status": data.get("status", "unknown"),
            "error": data.get("error"),
            "slurm_id": data.get("slurm_id"),
            "calculate_path": data.get("calculate_path"),
            "calc_type": data.get("calc_type"),
        }
        if data.get("calc_type") == "relaxation":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "max_force": data.get("max_force"),
                "stress": data.get("stress"),
                "ionic_steps": data.get("ionic_steps")
            })
            if data.get("total_magnetization") is not None:
                llm_friendly_result["total_magnetization"] = data.get("total_magnetization")
        elif data.get("calc_type") == "scf":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "efermi": data.get("efermi"),
                "band_gap": data.get("band_gap"),
                "is_metal": data.get("is_metal")
            })
            if data.get("total_magnetization") is not None:
                llm_friendly_result["total_magnetization"] = data.get("total_magnetization")
        elif data.get("calc_type") == "hse_bands":
            llm_friendly_result.update({
                "total_energy": data.get("total_energy"),
                "efermi": data.get("efermi"),
                "band_gap": data.get("band_gap"),
                "is_metal": data.get("is_metal")
            })
            if data.get("total_magnetization") is not None:
                llm_friendly_result["total_magnetization"] = data.get("total_magnetization")
        elif data.get("calc_type") == "nscf":
                llm_friendly_result.update({
                    "efermi": data.get("efermi"),
                    "band_gap": data.get("band_gap"),
                    "is_metal": data.get("is_metal")
                })
        return _to_builtin(llm_friendly_result)

    def _to_builtin(obj):
        """把 numpy 类型递归转成 Python 内置类型，以便 MCP 序列化"""
        if isinstance(obj, dict):
            return {k: _to_builtin(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_builtin(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return obj
    @mcp.tool(name="vasp_relaxation")
    async def vasp_relaxation_tool(structure_path: str, incar_tags: Optional[Dict] = None, kpoint_num: Optional[tuple[int, int, int]] = None, kpoint_density: Optional[float] = None, kpoint_style: str = "Gamma", potcar_map: Optional[Dict] = None, spin_polarized: bool = False, magmom: Optional[Union[Dict[str, float], List[float]]] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Submit a VASP structural relaxation job.
        
        Args:
            structure_path: Path to the structure file (supports CIF, POSCAR, etc.).
            incar_tags: Additional INCAR parameters to merge with defaults. Use None unless explicitly specified by the user.
            kpoint_num: K-point mesh as a tuple (nx, ny, nz). If not provided, the mesh is generated from kpoint_density.
            kpoint_density: Automatic k-point density used when kpoint_num is not given: about kpoint_density/a points along a lattice vector of length a (in Angstrom). Defaults to 40.
            kpoint_style: K-point mesh type, "Gamma" (Gamma-centred, default) or "Monkhorst-Pack". Prefer Gamma for hexagonal cells and for meshes with even subdivisions. Use the default unless explicitly specified by the user.
            potcar_map: POTCAR mapping as {element: potcar}, e.g., {"Bi": "Bi_d", "Se": "Se"}. Use None unless explicitly specified by the user.
            spin_polarized: Whether to run a spin-polarized (magnetic) calculation: ISPIN=2, or non-collinear moments along z when soc=True. Defaults to False. Set True for magnetic materials (e.g., compounds of Fe, Co, Ni, Mn, Cr, or open 4f shells).
            magmom: Initial magnetic moments in Bohr magnetons, only used with spin_polarized=True: either {element: moment}, e.g., {"Fe": 4.0}, or one value per atom in structure order (use opposite signs for antiferromagnetic order). Defaults to Materials Project values (5 for Fe, Mn, Ni, Cr, V, ...; 0.6 for other elements).
            output_dir: Absolute path of a directory for this calculation's files; they are written to output_dir/rlx/. Defaults to the server's work directory (work_dir/<calculation_id>/rlx/). Use None unless the user asks for a specific location. Refused if output_dir/rlx/ already exists and is not empty.
        Returns:
            A dict containing the submission result with keys:
            - calculation_id: Unique calculation identifier
            - slurm_id: SLURM job ID
            - success: Whether submission succeeded
            - error: Error message, if any
            - status: Job status ("pending"/"failed")
        """
        # 转换输入参数
        
        # 生成随机UUID
        calculation_id = str(uuid.uuid4())
        try:
            resolve_calc_dir(settings['work_dir'], calculation_id, "rlx", output_dir)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        try:
            struct = Structure.from_file(structure_path)
        except Exception as e:
            return {"success": False, "error": f"Failed to read structure from {structure_path}: {e}"}
        try:
            kpts, kpoint_num, kpoint_style = uniform_kpoints(struct, kpoint_num, 40 if kpoint_density is None else kpoint_density, kpoint_style)
            moments = resolve_moments(struct, spin_polarized, magmom)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        incar = {}
        incar.update(settings['VASP_default_INCAR']['relaxation'])
        incar.update(spin_incar(moments, soc=False))
        if incar_tags is not None:
            incar.update(incar_tags)
        
        # 执行计算
        # 写输入文件并调用 sbatch，放到线程里执行，避免阻塞事件循环
        result = await asyncio.to_thread(
            vasp_relaxation,
            calculation_id=calculation_id,
            work_dir=settings['work_dir'],
            output_dir=output_dir,
            struct=struct,
            kpoints=kpts,
            incar_dict=incar,
            attachment_path=attachment_path,
            potcar_map=potcar_map
        )
        
        # 保存记录
        result['calculation_id'] = calculation_id
        result['kpoint_num'] = kpoint_num
        result['kpoint_style'] = kpoint_style
        result['incar_tags'] = incar_tags
        result['incar'] = incar
        result['soc'] = bool(incar.get('LSORBIT', False))
        result['spin_polarized'] = effective_spin(incar, moments)
        result['magmom'] = moments
        write_record(calculation_id, result)
        
        llm_friendly_result = {
            'calculation_id': calculation_id,
            'slurm_id': result['slurm_id'],
            'success': result['success'],
            'error': result['error'],
            'status': result['status'],
            'calculate_path': result['calculate_path']
        }
        return llm_friendly_result

    @mcp.tool(name="vasp_scf")
    async def vasp_scf_tool(restart_id: Optional[str] = None, structure_path: Optional[str] = None, soc: bool=False, incar_tags: Optional[Dict] = None, kpoint_num: Optional[tuple[int, int, int]] = None, kpoint_density: Optional[float] = None, kpoint_style: str = "Gamma", potcar_map: Optional[Dict] = None, spin_polarized: Optional[bool] = None, magmom: Optional[Union[Dict[str, float], List[float]]] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Submit a VASP self-consistent field (SCF) job.
        
        Args:
            restart_id: ID of a previous calculation. If provided, reuse its structure and charge density. Its WAVECAR is reused only when its SOC and spin settings match this calculation.
            structure_path: Path to the structure file; required when restart_id is not provided.
            soc: Whether to include spin–orbit coupling. Defaults to False.
            incar_tags: Additional INCAR parameters to merge with defaults. Use None unless explicitly specified by the user.
            kpoint_num: K-point mesh as a tuple (nx, ny, nz). If not provided, the mesh is generated from kpoint_density.
            kpoint_density: Automatic k-point density used when kpoint_num is not given: about kpoint_density/a points along a lattice vector of length a (in Angstrom). Defaults to 40.
            kpoint_style: K-point mesh type, "Gamma" (Gamma-centred, default) or "Monkhorst-Pack". Prefer Gamma for hexagonal cells and for meshes with even subdivisions. Use the default unless explicitly specified by the user.
            potcar_map: POTCAR mapping as {element: potcar}, e.g., {"Bi": "Bi_pv", "Se": "Se_pv"}. Use None unless explicitly specified by the user.
            spin_polarized: Whether to run a spin-polarized (magnetic) calculation: ISPIN=2, or non-collinear moments along z when soc=True. Defaults to None: the setting of the restart calculation, or False without restart_id. Set True for magnetic materials (e.g., compounds of Fe, Co, Ni, Mn, Cr, or open 4f shells).
            magmom: Initial magnetic moments in Bohr magnetons, only used with spin_polarized=True: either {element: moment}, e.g., {"Fe": 4.0}, or one value per atom in structure order (use opposite signs for antiferromagnetic order). Defaults to the moments of the restart calculation, otherwise Materials Project values (5 for Fe, Mn, Ni, Cr, V, ...; 0.6 for other elements).
            output_dir: Absolute path of a directory for this calculation's files; they are written to output_dir/scf/. Defaults to the server's work directory (work_dir/<calculation_id>/scf/). Use None unless the user asks for a specific location. Refused if output_dir/scf/ already exists and is not empty.
        Returns:
            A dict containing the submission result with keys:
            - calculation_id: Unique calculation identifier
            - slurm_id: SLURM job ID
            - success: Whether submission succeeded
            - error: Error message, if any
            - status: Job status ("pending"/"failed")
            - warning: Present when the restart WAVECAR was not reused
        """
        # 转换输入参数
        
        # 生成随机UUID
        calculation_id = str(uuid.uuid4())
        try:
            resolve_calc_dir(settings['work_dir'], calculation_id, "scf", output_dir)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        restart_record = None
        if restart_id is not None:
            restart_record, err = await load_restart_record(restart_id)
            if err is not None:
                return {"success": False, "error": err}
            struct = restart_record['structure']
            chgcar_path = os.path.join(restart_record['calculate_path'], "CHGCAR")
            wavecar_path = os.path.join(restart_record['calculate_path'], "WAVECAR")
        else:
            if structure_path is None:
                return {"success": False, "error": "structure_path is required when restart_id is not provided"}
            else:
                try:
                    struct = Structure.from_file(structure_path)
                except Exception as e:
                    return {"success": False, "error": f"Failed to read structure from {structure_path}: {e}"}
            chgcar_path = None
            wavecar_path = None
        if spin_polarized is None:
            # 未指定时沿用前序计算的自旋设置
            spin_polarized = record_spin(restart_record) if restart_record is not None else False
        try:
            kpts, kpoint_num, kpoint_style = uniform_kpoints(struct, kpoint_num, 40 if kpoint_density is None else kpoint_density, kpoint_style)
            moments = resolve_moments(struct, spin_polarized, magmom, restart_record)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        incar = {}
        if soc:
            incar.update(settings['VASP_default_INCAR']['scf_soc'])
        else:
            incar.update(settings['VASP_default_INCAR']['scf_nsoc'])
        incar.update(spin_incar(moments, soc))
        if incar_tags is not None:
            incar.update(incar_tags)
        spin = effective_spin(incar, moments)

        # SOC/自旋设置不同的 WAVECAR 格式不兼容（如 vasp_std 与 vasp_ncl），不复制
        warning = None
        mismatch = restart_mismatch(restart_record, soc, spin) if restart_record is not None else None
        if mismatch is not None:
            wavecar_path = None
            warning = f"WAVECAR of the restart calculation was not reused: {mismatch}."
        
        # 执行计算
        # 写输入文件并调用 sbatch，放到线程里执行，避免阻塞事件循环
        result = await asyncio.to_thread(
            vasp_scf,
            calculation_id=calculation_id,
            work_dir=settings['work_dir'],
            output_dir=output_dir,
            struct=struct,
            kpoints=kpts,
            incar_dict=incar,
            chgcar_path=chgcar_path,
            wavecar_path=wavecar_path,
            attachment_path=attachment_path,
            potcar_map=potcar_map
        )
        
        # 保存记录
        result['calculation_id'] = calculation_id
        result['soc'] = soc
        result['spin_polarized'] = spin
        result['magmom'] = moments
        result['incar_tags'] = incar_tags
        result['incar'] = incar
        result['restart_id'] = restart_id
        result['kpoint_num'] = kpoint_num
        result['kpoint_style'] = kpoint_style
        write_record(calculation_id, result)
        
        llm_friendly_result = {
            'calculation_id': calculation_id,
            'slurm_id': result['slurm_id'],
            'success': result['success'],
            'error': result['error'],
            'status': result['status'],
            'calculate_path': result['calculate_path']
        }
        if warning is not None:
            llm_friendly_result['warning'] = warning
        return llm_friendly_result

    @mcp.tool(name="vasp_nscf_kpath")
    async def vasp_nscf_kpath_tool(restart_id: str, soc: Optional[bool] = None, incar_tags: Optional[Dict] = None, kpath: Optional[str] = None, n_kpoints: Optional[int] = None, potcar_map: Optional[Dict] = None, spin_polarized: Optional[bool] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Submit a VASP non-self-consistent field (NSCF) job for band structure. INCAR parameters should be consistent with the preceding SCF job where possible.
        
        Args:
            restart_id: ID of the preceding SCF calculation (required) to obtain converged charge density and wavefunction.
            soc: Whether to include spin–orbit coupling. Defaults to None, which reuses the SOC setting of the restart SCF calculation.
            incar_tags: Additional INCAR parameters to merge with defaults. Use None unless explicitly specified by the user.
            kpath: K-point path. Options:
                - None: Use the auto-generated high-symmetry path from pymatgen.
                - str: User-specified path of high-symmetry labels (ASE convention, "G" is Gamma), e.g., "GMKG".
                  Labels may carry digits, e.g., "GXY1Z". Break the path with "," or "|", e.g., "GXWKGLUWLK,UX".
                Use None unless explicitly specified by the user.
            n_kpoints: Number of points per segment along the k-path. Defaults to 16.
            potcar_map: POTCAR mapping as {element: potcar}, e.g., {"Bi": "Bi_pv", "Se": "Se_pv"}. Use None unless explicitly specified by the user.
            spin_polarized: Whether the calculation is spin-polarized. Defaults to None, which reuses the spin setting (and initial moments) of the restart SCF calculation. Leave as None unless explicitly specified by the user.
            output_dir: Absolute path of a directory for this calculation's files; they are written to output_dir/band/. Defaults to the server's work directory (work_dir/<calculation_id>/band/). Use None unless the user asks for a specific location. Refused if output_dir/band/ already exists and is not empty.
        Returns:
            A dict containing the submission result with keys:
            - calculation_id: Unique calculation identifier
            - slurm_id: SLURM job ID
            - success: Whether submission succeeded
            - error: Error message, if any
            - status: Job status ("pending"/"failed")
            - warning: Present when soc/spin_polarized differ from the restart SCF
        """
        # 生成随机UUID
        calculation_id = str(uuid.uuid4())
        try:
            resolve_calc_dir(settings['work_dir'], calculation_id, "band", output_dir)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        
        # 获取结构和前序计算文件
        scf_record, err = await load_restart_record(restart_id)
        if err is not None:
            return {"success": False, "error": err}
        struct: Structure = scf_record['structure']
        if soc is None:
            # 未指定时沿用前序SCF的SOC设置，保证WAVECAR格式一致
            soc = record_soc(scf_record)
        if spin_polarized is None:
            # 未指定时沿用前序SCF的自旋设置（ICHARG=11 读取的 CHGCAR 必须与 ISPIN 一致）
            spin_polarized = record_spin(scf_record)
        chgcar_path = os.path.join(scf_record['calculate_path'], "CHGCAR")
        wavecar_path = os.path.join(scf_record['calculate_path'], "WAVECAR")
        
        # 设置k点路径
        n_kpoints = 16 if n_kpoints is None else n_kpoints
        try:
            kpts = line_kpoints(struct, kpath, n_kpoints)
            moments = resolve_moments(struct, spin_polarized, None, scf_record)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        
        # 设置INCAR
        incar = {}
        if soc:
            incar.update(settings['VASP_default_INCAR']['nscf_soc'])
        else:
            incar.update(settings['VASP_default_INCAR']['nscf_nsoc'])
        incar.update(spin_incar(moments, soc))
        if incar_tags is not None:
            incar.update(incar_tags)
        spin = effective_spin(incar, moments)

        # 与前序SCF的 SOC/自旋设置不同时：WAVECAR 格式不兼容，不复制并从随机波函数开始；
        # 冻结的电荷密度（ICHARG=11）也与本次设置不一致，结果只是近似
        warning = None
        mismatch = restart_mismatch(scf_record, soc, spin)
        if mismatch is not None:
            wavecar_path = None
            if 'ISTART' not in (incar_tags or {}):
                incar['ISTART'] = 0
            warning = (f"Settings differ from the restart SCF: {mismatch}. Its WAVECAR was not reused, and the "
                       f"frozen SCF charge density (ICHARG=11) does not match this calculation, so the result is "
                       f"only approximate. For consistent results, run an SCF with the same settings first.")
        
        # 执行计算
        # 写输入文件并调用 sbatch，放到线程里执行，避免阻塞事件循环
        result = await asyncio.to_thread(
            vasp_nscf,
            calculation_id=calculation_id,
            work_dir=settings['work_dir'],
            output_dir=output_dir,
            struct=struct,
            kpoints=kpts,
            incar_dict=incar,
            chgcar_path=chgcar_path,
            wavecar_path=wavecar_path,
            attachment_path=attachment_path,
            potcar_map=potcar_map
        )
        
        # 保存记录
        result['calculation_id'] = calculation_id
        result['soc'] = soc
        result['incar_tags'] = incar_tags
        result['restart_id'] = restart_id
        result['spin_polarized'] = spin
        result['magmom'] = moments
        result['incar'] = incar
        result['kpath'] = kpath
        result['n_kpoints'] = n_kpoints
        write_record(calculation_id, result)
        
        llm_friendly_result = {
            'calculation_id': calculation_id,
            'slurm_id': result['slurm_id'],
            'success': result['success'],
            'error': result['error'],
            'status': result['status'],
            'calculate_path': result['calculate_path']
        }
        if warning is not None:
            llm_friendly_result['warning'] = warning
        return llm_friendly_result

    @mcp.tool(name="vasp_nscf_uniform")
    async def vasp_nscf_uniform_tool(restart_id: str, soc: Optional[bool] = None, incar_tags: Optional[Dict] = None, kpoint_num: Optional[tuple[int, int, int]] = None, kpoint_density: Optional[float] = None, kpoint_style: str = "Gamma", potcar_map: Optional[Dict] = None, spin_polarized: Optional[bool] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Submit a VASP non-self-consistent field (NSCF) job on a uniform k-point mesh (e.g., for DOS). INCAR parameters should be consistent with the preceding SCF job where possible.
        
        Args:
            restart_id: ID of the preceding SCF calculation (required) to obtain converged charge density and wavefunction.
            soc: Whether to include spin–orbit coupling. Defaults to None, which reuses the SOC setting of the restart SCF calculation.
            incar_tags: Additional INCAR parameters to merge with defaults. Use None unless explicitly specified by the user.
            kpoint_num: K-point mesh as a tuple (nx, ny, nz). If not provided, the mesh is generated from kpoint_density.
            kpoint_density: Automatic k-point density used when kpoint_num is not given: about kpoint_density/a points along a lattice vector of length a (in Angstrom). Defaults to 100 (denser than the SCF default of 40).
            kpoint_style: K-point mesh type, "Gamma" (Gamma-centred, default) or "Monkhorst-Pack". Prefer Gamma for hexagonal cells and for meshes with even subdivisions. Use the default unless explicitly specified by the user.
            potcar_map: POTCAR mapping as {element: potcar}, e.g., {"Bi": "Bi_pv", "Se": "Se_pv"}. Use None unless explicitly specified by the user.
            spin_polarized: Whether the calculation is spin-polarized. Defaults to None, which reuses the spin setting (and initial moments) of the restart SCF calculation. Leave as None unless explicitly specified by the user.
            output_dir: Absolute path of a directory for this calculation's files; they are written to output_dir/dos/. Defaults to the server's work directory (work_dir/<calculation_id>/dos/). Use None unless the user asks for a specific location. Refused if output_dir/dos/ already exists and is not empty.
        Returns:
            A dict containing the submission result with keys:
            - calculation_id: Unique calculation identifier
            - slurm_id: SLURM job ID
            - success: Whether submission succeeded
            - error: Error message, if any
            - status: Job status ("pending"/"failed")
            - warning: Present when soc/spin_polarized differ from the restart SCF
        """
        # 生成随机UUID
        calculation_id = str(uuid.uuid4())
        try:
            resolve_calc_dir(settings['work_dir'], calculation_id, "dos", output_dir)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        
        # 获取结构和前序计算文件
        scf_record, err = await load_restart_record(restart_id)
        if err is not None:
            return {"success": False, "error": err}
        struct: Structure = scf_record['structure']
        if soc is None:
            # 未指定时沿用前序SCF的SOC设置，保证WAVECAR格式一致
            soc = record_soc(scf_record)
        if spin_polarized is None:
            # 未指定时沿用前序SCF的自旋设置（ICHARG=11 读取的 CHGCAR 必须与 ISPIN 一致）
            spin_polarized = record_spin(scf_record)
        chgcar_path = os.path.join(scf_record['calculate_path'], "CHGCAR")
        wavecar_path = os.path.join(scf_record['calculate_path'], "WAVECAR")
        
        # 设置k点
        try:
            kpts, kpoint_num, kpoint_style = uniform_kpoints(struct, kpoint_num, 100 if kpoint_density is None else kpoint_density, kpoint_style)
            moments = resolve_moments(struct, spin_polarized, None, scf_record)
        except ValueError as e:
            return {"success": False, "error": str(e)}
        
        # 设置INCAR
        incar = {}
        if soc:
            incar.update(settings['VASP_default_INCAR']['nscf_soc'])
        else:
            incar.update(settings['VASP_default_INCAR']['nscf_nsoc'])
        incar.update(spin_incar(moments, soc))
        if incar_tags is not None:
            incar.update(incar_tags)
        spin = effective_spin(incar, moments)

        # 与前序SCF的 SOC/自旋设置不同时：WAVECAR 格式不兼容，不复制并从随机波函数开始；
        # 冻结的电荷密度（ICHARG=11）也与本次设置不一致，结果只是近似
        warning = None
        mismatch = restart_mismatch(scf_record, soc, spin)
        if mismatch is not None:
            wavecar_path = None
            if 'ISTART' not in (incar_tags or {}):
                incar['ISTART'] = 0
            warning = (f"Settings differ from the restart SCF: {mismatch}. Its WAVECAR was not reused, and the "
                       f"frozen SCF charge density (ICHARG=11) does not match this calculation, so the result is "
                       f"only approximate. For consistent results, run an SCF with the same settings first.")
        
        # 执行计算
        # 写输入文件并调用 sbatch，放到线程里执行，避免阻塞事件循环
        result = await asyncio.to_thread(
            vasp_nscf,
            calculation_id=calculation_id,
            work_dir=settings['work_dir'],
            output_dir=output_dir,
            subdir="dos",
            struct=struct,
            kpoints=kpts,
            incar_dict=incar,
            chgcar_path=chgcar_path,
            wavecar_path=wavecar_path,
            attachment_path=attachment_path,
            potcar_map=potcar_map
        )
        
        # 保存记录
        result['calculation_id'] = calculation_id
        result['soc'] = soc
        result['incar_tags'] = incar_tags
        result['restart_id'] = restart_id
        result['spin_polarized'] = spin
        result['magmom'] = moments
        result['incar'] = incar
        result['kpoint_num'] = kpoint_num
        result['kpoint_style'] = kpoint_style
        write_record(calculation_id, result)
        
        llm_friendly_result = {
            'calculation_id': calculation_id,
            'slurm_id': result['slurm_id'],
            'success': result['success'],
            'error': result['error'],
            'status': result['status'],
            'calculate_path': result['calculate_path']
        }
        if warning is not None:
            llm_friendly_result['warning'] = warning
        return llm_friendly_result

    # 混成泛函默认参数（HSE06）；配置文件 VASP_default_INCAR.hse 可覆盖
    HSE_DEFAULT_INCAR = {"LHFCALC": True, "HFSCREEN": 0.2, "ALGO": "Damped", "TIME": 0.4}

    @mcp.tool(name="vasp_hse_bands")
    async def vasp_hse_bands_tool(restart_id: str, incar_tags: Optional[Dict] = None, kpath: Optional[str] = None, n_kpoints: Optional[int] = None, potcar_map: Optional[Dict] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Submit a hybrid-functional (HSE06 by default) band structure job.
        Hybrid functionals cannot use the ICHARG=11 NSCF of vasp_nscf_kpath. This tool instead runs one self-consistent
        hybrid calculation whose k-points are the irreducible k-points of the restart SCF (with their weights) plus
        zero-weight k-points along the band path; the band structure is read from the zero-weight k-points.
        Recommended workflow: vasp_relaxation -> vasp_scf (PBE, with the k-mesh wanted for the hybrid run) ->
        vasp_hse_bands(restart_id=<that SCF>). The SCF's WAVECAR is the starting point, and its SOC, spin and
        magnetic-moment settings are reused, so run that SCF with the settings you want here.
        Hybrid calculations are expensive: the cost grows quickly with the number of atoms and with the total number
        of k-points (mesh + path). For large cells, use fewer n_kpoints or add NKRED through incar_tags.

        Args:
            restart_id: ID of a completed SCF calculation (required), normally PBE. Its k-mesh, structure, WAVECAR and SOC/spin settings are reused.
            incar_tags: Additional INCAR parameters, merged over the SCF defaults and the hybrid defaults (LHFCALC=True, HFSCREEN=0.2, ALGO=Damped, TIME=0.4), e.g. {"AEXX": 0.25, "NKRED": 2}. Use None unless explicitly specified by the user.
            kpath: K-point path. Options:
                - None: Use the auto-generated high-symmetry path from pymatgen.
                - str: User-specified path of high-symmetry labels (ASE convention, "G" is Gamma), e.g., "GMKG".
                  Labels may carry digits, e.g., "GXY1Z". Break the path with "," or "|", e.g., "GXWKGLUWLK,UX".
                Use None unless explicitly specified by the user.
            n_kpoints: Number of points per segment along the k-path, including both ends. Defaults to 10 (fewer than vasp_nscf_kpath, to limit cost).
            potcar_map: POTCAR mapping as {element: potcar}; should match the restart SCF. Use None unless explicitly specified by the user.
            output_dir: Absolute path of a directory for this calculation's files; they are written to output_dir/hse_band/. Defaults to the server's work directory (work_dir/<calculation_id>/hse_band/). Use None unless the user asks for a specific location. Refused if output_dir/hse_band/ already exists and is not empty.
        Returns:
            A dict containing the submission result with keys:
            - calculation_id: Unique calculation identifier
            - slurm_id: SLURM job ID
            - success: Whether submission succeeded
            - error: Error message, if any
            - status: Job status ("pending"/"failed")
            - n_kpoints_total: Total number of k-points in the job (SCF mesh + path)
            - warning: Present when the restart SCF has no WAVECAR to start from
        """
        calculation_id = str(uuid.uuid4())
        try:
            resolve_calc_dir(settings['work_dir'], calculation_id, "hse_band", output_dir)
        except ValueError as e:
            return {"success": False, "error": str(e)}

        scf_record, err = await load_restart_record(restart_id)
        if err is not None:
            return {"success": False, "error": err}
        if scf_record.get('calc_type') != "scf":
            return {"success": False, "error": (
                f"restart_id must be an SCF calculation (vasp_scf), got calc_type={scf_record.get('calc_type')!r}")}
        ibzkpt_path = os.path.join(scf_record['calculate_path'], "IBZKPT")
        if not os.path.exists(ibzkpt_path):
            return {"success": False, "error": f"IBZKPT not found in {scf_record['calculate_path']}; cannot reuse the SCF k-mesh"}
        struct: Structure = scf_record['structure']
        soc = record_soc(scf_record)
        spin = record_spin(scf_record)

        n_kpoints = 10 if n_kpoints is None else n_kpoints
        try:
            ibzkpt = Kpoints.from_file(ibzkpt_path)
            kpts = hse_band_kpoints(ibzkpt, line_kpoints(struct, kpath, n_kpoints))
            moments = resolve_moments(struct, spin, None, scf_record)
        except (ValueError, OSError) as e:
            return {"success": False, "error": str(e)}

        # 设置INCAR：SCF 默认值 + 自旋设置 + 混成泛函参数 + 用户参数
        incar = {}
        incar.update(settings['VASP_default_INCAR']['scf_soc' if soc else 'scf_nsoc'])
        incar.update(spin_incar(moments, soc))
        incar.update(HSE_DEFAULT_INCAR)
        incar.update(settings['VASP_default_INCAR'].get('hse') or {})
        if incar_tags is not None:
            incar.update(incar_tags)
        if int(incar.get('ICHARG', 0) or 0) >= 10:
            return {"success": False, "error": "ICHARG >= 10 (non-self-consistent) cannot be used with hybrid functionals"}

        chgcar_path = os.path.join(scf_record['calculate_path'], "CHGCAR")
        wavecar_path = os.path.join(scf_record['calculate_path'], "WAVECAR")
        warning = None
        if not (os.path.exists(wavecar_path) and os.path.getsize(wavecar_path) > 0):
            warning = ("The restart SCF has no WAVECAR (LWAVE=False?); the hybrid run starts from random "
                       "wavefunctions and will take more electronic steps.")

        result = await asyncio.to_thread(
            vasp_nscf,
            calculation_id=calculation_id,
            work_dir=settings['work_dir'],
            output_dir=output_dir,
            struct=struct,
            kpoints=kpts,
            incar_dict=incar,
            chgcar_path=chgcar_path,
            wavecar_path=wavecar_path,
            attachment_path=attachment_path,
            potcar_map=potcar_map,
            calc_type="hse_bands",
            subdir="hse_band",
        )

        # 保存记录
        result['calculation_id'] = calculation_id
        result['soc'] = soc
        result['spin_polarized'] = effective_spin(incar, moments)
        result['magmom'] = moments
        result['incar_tags'] = incar_tags
        result['incar'] = incar
        result['restart_id'] = restart_id
        result['kpath'] = kpath
        result['n_kpoints'] = n_kpoints
        result['kpoint_num'] = scf_record.get('kpoint_num')
        result['kpoint_style'] = scf_record.get('kpoint_style')
        write_record(calculation_id, result)

        llm_friendly_result = {
            'calculation_id': calculation_id,
            'slurm_id': result['slurm_id'],
            'success': result['success'],
            'error': result['error'],
            'status': result['status'],
            'calculate_path': result['calculate_path'],
            'n_kpoints_total': kpts.num_kpts,
        }
        if warning is not None:
            llm_friendly_result['warning'] = warning
        return llm_friendly_result

    @mcp.tool(name="check_calculation_status")
    async def check_calculation_status_tool(calculation_ids: List[str]) -> Dict[str, Any]:
        """
        Check the status of calculation jobs and return results.
        
        Args:
            calculation_ids: List of calculation IDs to check
        
        Returns:
            A dict mapping each calculation_id to the following structure:
            {
                calculation_id: {
                    "slurm_id": "12345",
                    "calc_type": "relaxation",
                    "calculate_path": "/path/to/calculation",
                    "status": "pending/running/completed/not_converged/failed/timeout/cancelled/error",
                    ... other result fields
                }
            }
            "not_converged" means VASP finished but the electronic (or, for relaxations, ionic)
            loop hit NELM (or NSW); "error" explains what to do. Such a calculation cannot be
            used as restart_id. "failed" also covers jobs whose results could not be read.
        """
        # 从记录中获取计算信息
        calc_dict = {}
        llm_friendly_result = {}
        
        # 收集有效的计算记录
        for calc_id in calculation_ids:
            record = read_record(calc_id)
            if record is not None:
                calc_dict[calc_id] = record
        
        # 对有记录的计算检查SLURM状态
        if calc_dict:
            # check_status 调用 squeue/sacct，放到线程里执行，避免阻塞事件循环
            updated_results = await asyncio.to_thread(check_status, calc_dict)
            # 更新记录
            for calc_id, result in updated_results.items():
                write_record(calc_id, result)
                calc_dict[calc_id] = result
        
        # 为所有计算ID构建返回结果
        for calc_id in calculation_ids:
            if calc_id in calc_dict:
                data = calc_dict[calc_id]
                llm_friendly_result[calc_id] = extract_llm_friendly_result(data)
            else:
                llm_friendly_result[calc_id] = {
                    "error": f"Calculation record {calc_id} not found",
                    "status": "unknown"
                }
        
        return llm_friendly_result

    plot_dir = os.path.join(settings['work_dir'], 'plots')
    plot_timeout = float(settings.get('plot_timeout', 300))

    async def run_plot_subprocess(plot_code: str, data: Dict[str, Any]) -> tuple[bool, str]:
        """在子进程中执行画图代码，返回 (是否成功, 图片路径或错误信息)"""
        os.makedirs(plot_dir, exist_ok=True)
        job_dir = tempfile.mkdtemp(prefix='.plot_job_', dir=plot_dir)
        input_path = os.path.join(job_dir, 'input.pkl')
        try:
            def dump():
                with open(input_path, 'wb') as f:
                    pickle.dump({'code': plot_code, 'data': data}, f)
            await asyncio.to_thread(dump)

            proc = await asyncio.create_subprocess_exec(
                sys.executable, '-I', python_plot.__file__, input_path, plot_dir,
                cwd=job_dir, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=plot_timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return False, f"画图代码运行超过 {plot_timeout:.0f} 秒，已被终止"

            result_path = input_path + '.result.json'
            if not os.path.exists(result_path):
                tail = stderr.decode(errors='replace')[-2000:]
                return False, f"画图进程异常退出（返回码 {proc.returncode}）：{tail}"
            with open(result_path) as f:
                result = json.load(f)
            return bool(result['success']), result['result']
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    @mcp.tool(name="python_plot")
    async def python_plot_tool(calculation_ids: List[str], plot_code: str, description: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute Python plotting code based on the specified calculation result data.
        The code runs in a separate process and is stopped after a time limit (5 minutes by default).
        Note: Do not use plt.show() or plt.savefig() in plot_code, and do NOT call plt.close().
        For multiple figures, call this tool multiple times, otherwise images will be overwritten.

        Args:
            calculation_ids: List of calculation IDs to extract result data
            plot_code: Python plotting code. The data will be provided as a dict named `data`,
                       where keys are calculation_id and values are the corresponding results.
                    
                       Available libraries and objects:
                       - matplotlib.pyplot (as plt)
                       - numpy (as np)
                       - pandas (as pd)
                       - pymatgen.core.Structure (as Structure)
                       - pymatgen.core.Element (as Element)
                       - pymatgen.core.Lattice (as Lattice)
                       - pymatgen.electronic_structure.bandstructure.BandStructure (as BandStructure)
                       - pymatgen.electronic_structure.dos.CompleteDos (as CompleteDos)
                       - pymatgen.io.vasp.Vasprun (as Vasprun)
                    
                       Data format notes:
                       - `data` is a dict mapping calculation_id to its result dict
                       - Results contain raw pymatgen objects; you can directly use pymatgen methods for processing and plotting
                       - Common fields include:
                           * 'structure': pymatgen.core.Structure
                           * 'band_structure': pymatgen.electronic_structure.bandstructure.BandStructure  
                           * 'dos': pymatgen.electronic_structure.dos.CompleteDos
                           * 'total_energy': float
                           * 'efermi': float
                           * 'band_gap': dict with keys "energy", "direct", "transition"
                           * 'stress': float
                           * 'eigen_values': numpy.ndarray
                    
                       Example 1: Plot band structure (use this when there is no special requirement)
                       ```python
                       # Get the first calculation data
                       band_calc_id = list(data.keys())[0]
                       calc_data = data[band_calc_id]
                       
                       # Plot band structure
                       if 'band_structure' in calc_data:
                           bs = calc_data['band_structure']  # BandStructure object
                           plt.figure(figsize=(10, 6))
                           
                           # Use pymatgen built-in plotter
                           from pymatgen.electronic_structure.plotter import BSPlotter
                           plotter = BSPlotter(bs)
                           plotter.get_plot(ylim=[-2, 2])
                           plt.axhline(y=0, color='r', linestyle='--', label='Fermi level')
                           plt.ylabel('Energy - E_fermi (eV)')
                           plt.xlabel('k-point')
                           plt.legend()
                       ```
                       Example 2: Plot band structure (for special requirements, e.g., overlay two band structures)
                       ```python
                       # Get the first calculation data
                       band_calc_id = list(data.keys())[0]
                       calc_data = data[band_calc_id]
                       
                       # Plot band structure
                       if 'band_structure' in calc_data:
                           bs = calc_data['band_structure']  # BandStructure object
                           # Extract plot data via pymatgen
                           from pymatgen.electronic_structure.plotter import BSPlotter
                           plotter = BSPlotter(bs)
                           ax = plt.gca()
                           data = plotter.bs_plot_data(bs)
                           # Draw
                           for spin in bs.bands:
                               ls = "-" if str(spin) == "1" else "--"
                               for dist, ene in zip(data["distances"], data["energy"][str(spin)], strict=True):
                                   ax.plot(dist, ene.T, ls=ls, c="blue")

                           ax.set_xticks(data["ticks"]["distance"], data["ticks"]["label"])
                           for distance in data["ticks"]["distance"]:
                               ax.axvline(x=distance, color='black', linewidth=0.5)
                           plt.axhline(y=0, color='r', linestyle='--', label='Fermi level')
                           plt.xlim(np.min(data["distances"]), np.max(data["distances"]))
                           plt.ylim(-5, 5)
                           plt.ylabel('Energy - E_fermi (eV)')
                           plt.xlabel('k points')
                       ```
                       Example 3: Plot DOS
                       ```python
                       # Get DOS calculation data
                       dos_calc_id = list(data.keys())[0]
                       dos_data = data[dos_calc_id]
                       # Plot DOS
                       if 'dos' in dos_data:
                           dos = dos_data['dos']  # CompleteDos object
                           plt.figure(figsize=(8, 6))
                           # Use pymatgen built-in plotter
                           from pymatgen.electronic_structure.plotter import DosPlotter
                           plotter = DosPlotter()
                           plotter.add_dos("Total DOS", dos)
                           plotter.get_plot(xlim=[-5, 5])
                       ```
            description: Optional description for the figure
        
        Returns:
            A dict with keys:
            - success: Whether execution succeeded
            - error: Error message, if any
            - plot_path: Path to the generated image file
            - calculation_data_summary: Summary of the data used
        """
        
        # 提取计算数据
        calculation_data = extract_calculation_data(calculation_ids)
        # 检查是否有有效的计算数据
        valid_data = {k: v for k, v in calculation_data.items() if v is not None}
        if not valid_data:
            return {
                'success': False,
                'error': f'没有找到有效的计算数据。提供的计算ID: {calculation_ids}',
                'plot_path': None,
                'image_base64': None,
                'calculation_data_summary': None
            }
        
        # 创建数据摘要
        data_summary = {}
        for calc_id, data in valid_data.items():
            if data:
                summary = {
                    'calculation_id': calc_id,
                    'success': data.get('success', False),
                    'total_energy': data.get('total_energy', None),
                    'available_keys': list(data.keys())
                }
                data_summary[calc_id] = summary
        
        # 执行画图代码：在子进程中运行，避免阻塞事件循环，也避免画图代码卡住或崩溃时拖垮服务器
        success, result = await run_plot_subprocess(plot_code, valid_data)
        if success:
            return {
                'success': True,
                'error': None,
                'plot_path': result,
                'description': description
            }
        else:
            return {
                'success': False,
                'error': result,
                'plot_path': None,
                'calculation_data_summary': data_summary,
                'description': description
            }

    @mcp.tool(name="search_materials_project")
    async def search_materials_project_tool(search_criteria: Dict[str, Any], limit: int = 10) -> Dict[str, Any]:
        """
        Args:
            search_criteria: Search filters with the following keys:
                - material_id: str, e.g., "mp-1234"
                - formula: str, e.g., "TiO2"
                - elements: List[str], e.g., ["Ti", "O"]
                - exclude_elements: List[str], elements to exclude
                - band_gap: Tuple[float, float], band gap range (min, max), e.g., (1.0, 3.0)
                - energy_above_hull: Tuple[float, float], formation energy range (min, max)
                - num_sites: Tuple[int, int], number of sites range (min, max)
                - spacegroup_number: int, space group number
                - crystal_system: str, one of "Triclinic", "Monoclinic", "Orthorhombic", "Tetragonal", "Trigonal", "Hexagonal", "Cubic"
                - is_gap_direct: bool, whether the band gap is direct
            limit: Maximum number of results to return
            
        Returns:
            Dict with search results and download status
        """
        result = search_materials_project(api_key=mp_api_key, search_criteria=search_criteria, download_path=structure_path, limit=limit)
        return result

    @mcp.tool(name="analyze_crystal_structure")
    async def analyze_crystal_structure_tool(struct_path: str) -> Dict[str, Any]:
        """
        Args:
            struct_path: Structure input; can be a file path or a pymatgen Structure object
        """
        return analyze_crystal_structure(struct_path)

    @mcp.tool(name="create_crystal_structure")
    async def create_crystal_structure_tool(positions: List[List[float]], elements: List[str], lattice_vectors: List[List[float]], cartesian: bool) -> Dict[str, Any]:
        """
        Create a crystal structure given atomic positions, elements, and lattice vectors, and save it to a file.
        Args:
            positions: Atomic positions, e.g., [[x1, y1, z1], [x2, y2, z2], ...]
            elements: List of element symbols, e.g., ["Li", "F"]
            lattice_vectors: Lattice vectors, e.g., [[a1, b1, c1], [a2, b2, c2], [a3, b3, c3]]
            cartesian: Whether positions are in Cartesian coordinates
        Returns:
            Dict containing the path to the created structure file
        """
        return create_crystal_structure(np.array(positions), elements, np.array(lattice_vectors), cartesian, structure_path)

    @mcp.tool(name="make_supercell")
    async def make_supercell_tool(struct_path: str, supercell_matrix: List[List[int]]) -> Dict[str, Any]:
        """
        Args:
            struct_path: Structure input; can be a file path or a pymatgen Structure object
            supercell_matrix: 3 by 3 matrix, supercell matrix.
        return:
            Dict containing the path to the created structure file
        """
        return make_supercell(struct_path, supercell_matrix)

    @mcp.tool(name="scale_structure")
    async def scale_structure_tool(struct_path: str, scale_factors: List[int]) -> Dict[str, Any]:
        """
        Args:
            struct_path: Structure input; can be a file path or a pymatgen Structure object
            scale_factors: Scale factors, e.g., [2, 2, 1]
        return:
            Dict containing the path to the created structure file
        """
        return scale_structure(struct_path, scale_factors)

    @mcp.tool(name="symmetrize_structure")
    async def symmetrize_structure_tool(struct_path: str) -> Dict[str, Any]:
        """
        Args:
            struct_path: Structure input; can be a file path or a pymatgen Structure object
        """
        return symmetrize_structure(struct_path)

    @mcp.tool(name="list_calculations")
    async def list_calculations_tool(calc_type: Optional[str] = None, status: Optional[str] = None, limit: Optional[int] = 50) -> Dict[str, Any]:
        """
        List calculation records.
        
        Args:
            calc_type: Filter by calculation type ("relaxation", "scf", "nscf", "hse_bands")
            status: Filter by status ("submitted", "pending", "running", "completed", "not_converged", "failed", "timeout", "cancelled", "error")
            limit: Maximum number of records to return, default 50
        
        Returns:
            result_dict: A dict containing the list of records
        """
        try:
            calculations = db.list_calculations(calc_type=calc_type, status=status, limit=limit)
            return {
                "success": True,
                "calculations": calculations,
                "total_count": len(calculations)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "calculations": []
            }

    @mcp.tool(name="get_database_statistics")
    async def get_database_statistics_tool() -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Database statistics including total records, distribution by type and status, etc.
        """
        try:
            stats = db.get_statistics()
            return {
                "success": True,
                "statistics": stats
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "statistics": {}
            }

    @mcp.tool(name="delete_calculation")
    async def delete_calculation_tool(calculation_id: str) -> Dict[str, Any]:
        """
        Delete a calculation record.
        
        Args:
            calculation_id: ID of the record to delete
        
        Returns:
            Result of the deletion operation
        """
        try:
            success = db.delete_record(calculation_id)
            if success:
                return {
                    "success": True,
                    "message": f"成功删除计算记录 {calculation_id}"
                }
            else:
                return {
                    "success": False,
                    "error": f"计算记录 {calculation_id} 不存在"
                }
        except Exception as e:
            return {
                "success": False,
                "error": f"删除计算记录时出错: {str(e)}"
            }

    @mcp.tool(name="check_files_exist")
    async def check_files_exist(file_paths: list[str]) -> Dict[str, Any]:
        """
        Check whether each file in the list exists.
        
        Args:
            file_paths: List of file paths to check
        
        Returns:
            exist_dict: A dict of path -> bool, e.g.,
            {
                "file_path1": True,
                "file_path2": True,
                ......
            }
        """

        files_exist = {}
        for path in file_paths:
            files_exist[path] = os.path.exists(path)
        return files_exist

    @mcp.tool(name="read_calc_results_from_db")
    async def read_calc_results_from_db(calc_ids: list[str]) -> Dict[str, Any]:
        """
        Read calculation records.
        Args:
            calc_ids: List of calculation IDs to read
        
        Returns:
            A dict mapping each calculation_id to the following structure:
            {
                calculation_id: {
                    "slurm_id": "12345",
                    "calc_type": "relaxation",
                    "calculate_path": "/path/to/calculation",
                    "status": "pending/running/completed/not_converged/failed/timeout/cancelled/error",
                    ... other result fields
                }
            }
            "not_converged" means VASP finished but the electronic (or, for relaxations, ionic)
            loop hit NELM (or NSW); "error" explains what to do. Such a calculation cannot be
            used as restart_id. "failed" also covers jobs whose results could not be read.
        """
        llm_friendly_results = {}
        for calc_id in calc_ids:
            data = read_record(calc_id)
            if data is not None:
                llm_friendly_results[calc_id] = extract_llm_friendly_result(data)
            else:
                llm_friendly_results[calc_id] = {"error": "calc_id not found!"}
        return llm_friendly_results

    @mcp.tool(name="cancel_slurm_job")
    async def cancel_slurm_job_tool(calc_ids: list[str]) -> Dict[str, Any]:
        """
        Cancel SLURM jobs.
        
        Args:
            calc_ids: List of calculation IDs to cancel
        
        Returns:
            Result of the cancellation operations
        """
        result_dict = {}
        for calc_id in calc_ids:
            try:
                data = read_record(calc_id)
                if data is not None:
                    # 排队中、刚提交和运行中的任务都可以取消
                    if data.get("status") in ("submitted", "pending", "running"):
                        result = cancel_slurm_job(data.get("slurm_id"))
                        data["status"] = "cancelled"
                        write_record(calc_id, data)
                        result_dict[calc_id] = result
                    else:
                        result_dict[calc_id] = {"success": True, "message": f"SLURM job {data.get('slurm_id')} is not queued or running (status: {data.get('status')})"}
            except Exception as e:
                result_dict[calc_id] = {"success": False, "error": str(e)}
            
        return result_dict

    mcp.run(transport="streamable-http")

if __name__ == '__main__':
    main()
