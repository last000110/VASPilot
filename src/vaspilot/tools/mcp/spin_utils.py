"""自旋极化相关的工具函数：初始磁矩、INCAR 设置、从前序计算继承自旋/SOC 设置。"""
from typing import Any, Dict, List, Optional, Union

from pymatgen.core import Structure

# 未指定 magmom 时的初始磁矩（μB），与 Materials Project 的 MPRelaxSet 一致：
# 列出的元素用表中的值，其余元素用 0.6
try:
    from pymatgen.io.vasp.sets import MPRelaxSet

    DEFAULT_MAGMOMS: Dict[str, float] = {
        k: float(v) for k, v in MPRelaxSet.CONFIG["INCAR"]["MAGMOM"].items() if k.isalpha()
    }
except Exception:  # pragma: no cover - 旧版 pymatgen 没有这个配置时的兜底
    DEFAULT_MAGMOMS = {"Ce": 5, "Co": 0.6, "Cr": 5, "Eu": 10, "Fe": 5, "Mn": 5, "Mo": 5, "Ni": 5, "V": 5, "W": 5}
DEFAULT_MAGMOM_OTHER = 0.6

MagmomInput = Optional[Union[Dict[str, float], List[float]]]


def site_magmoms(struct: Structure, magmom: MagmomInput) -> List[float]:
    """把 magmom 参数换成与 POSCAR 原子顺序一致的逐原子初始磁矩列表。

    magmom 可以是 None（使用默认值）、{元素: 磁矩}（未列出的元素用默认值）或逐原子列表。
    """
    symbols = [site.specie.symbol for site in struct]
    if magmom is None:
        return [DEFAULT_MAGMOMS.get(s, DEFAULT_MAGMOM_OTHER) for s in symbols]
    if isinstance(magmom, dict):
        unknown = set(magmom) - set(symbols)
        if unknown:
            raise ValueError(f"magmom has elements not in the structure: {sorted(unknown)}")
        return [float(magmom[s]) if s in magmom else DEFAULT_MAGMOMS.get(s, DEFAULT_MAGMOM_OTHER)
                for s in symbols]
    moments = [float(m) for m in magmom]
    if len(moments) != len(symbols):
        raise ValueError(f"magmom list has {len(moments)} values but the structure has {len(symbols)} atoms")
    return moments


def spin_incar(moments: Optional[List[float]], soc: bool) -> Dict[str, Any]:
    """自旋极化计算需要的 INCAR 参数；moments 为 None 表示非自旋极化，不改默认值。

    SOC（非共线）计算中每个原子的磁矩沿 z 方向，即 MAGMOM = 0 0 m。
    """
    if moments is None:
        return {}
    if soc:
        return {"MAGMOM": [x for m in moments for x in (0.0, 0.0, m)]}
    return {"ISPIN": 2, "MAGMOM": moments}


def record_soc(record: Dict[str, Any]) -> bool:
    """前序计算是否包含 SOC（结构优化等没有记录 soc 的视为 False）。"""
    if record.get("soc") is not None:
        return bool(record["soc"])
    incar = record.get("incar") or record.get("incar_tags") or {}
    return bool(incar.get("LSORBIT", False))


def record_spin(record: Dict[str, Any]) -> bool:
    """前序计算是否为自旋极化（兼容只记录了 incar_tags 的旧记录）。"""
    if record.get("spin_polarized") is not None:
        return bool(record["spin_polarized"])
    incar = record.get("incar") or record.get("incar_tags") or {}
    return int(incar.get("ISPIN", 1) or 1) == 2


def resolve_moments(struct: Structure, spin_polarized: bool, magmom: MagmomInput,
                    restart_record: Optional[Dict[str, Any]] = None) -> Optional[List[float]]:
    """确定逐原子初始磁矩；非自旋极化返回 None。

    未给 magmom 时，优先沿用前序计算的磁矩（原子数一致时），否则使用默认值。
    """
    if not spin_polarized:
        if magmom is not None:
            raise ValueError("magmom was given but spin_polarized is False; set spin_polarized=True")
        return None
    if magmom is None and restart_record is not None:
        previous = restart_record.get("magmom")
        if previous is not None and len(previous) == len(struct):
            return [float(m) for m in previous]
    return site_magmoms(struct, magmom)


def effective_spin(incar: Dict[str, Any], moments: Optional[List[float]]) -> bool:
    """最终 INCAR 是否为自旋极化（incar_tags 里直接给 ISPIN=2 也算）。"""
    return moments is not None or int(incar.get("ISPIN", 1) or 1) == 2
