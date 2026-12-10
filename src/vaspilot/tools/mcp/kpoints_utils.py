"""K 点生成工具：均匀网格 (Gamma / Monkhorst-Pack) 与能带路径。"""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from ase.dft.kpoints import parse_path_string
from pymatgen.core import Structure
from pymatgen.io.vasp import Kpoints

_STYLE_ALIASES = {
    "gamma": "Gamma",
    "g": "Gamma",
    "monkhorst-pack": "Monkhorst-Pack",
    "monkhorst_pack": "Monkhorst-Pack",
    "monkhorstpack": "Monkhorst-Pack",
    "monkhorst": "Monkhorst-Pack",
    "mp": "Monkhorst-Pack",
}


def normalize_kpoint_style(style: Optional[str]) -> str:
    """把 kpoint_style 规范化为 "Gamma" 或 "Monkhorst-Pack"；无法识别时抛出 ValueError。"""
    if style is None:
        return "Gamma"
    key = str(style).strip().lower()
    if key not in _STYLE_ALIASES:
        raise ValueError(
            f"Unknown kpoint_style {style!r}; use 'Gamma' or 'Monkhorst-Pack'"
        )
    return _STYLE_ALIASES[key]


def mesh_from_density(struct: Structure, density: float) -> Tuple[int, int, int]:
    """按密度自动生成网格：每个方向 ceil(factor / 晶格常数)，factor = density * (abc/V)^(1/3)。"""
    if density is None or density <= 0:
        raise ValueError(f"kpoint_density must be positive, got {density!r}")
    lat = struct.lattice
    factor = density * np.power(lat.a * lat.b * lat.c / lat.volume, 1 / 3)
    return tuple(max(math.ceil(factor / x), 1) for x in (lat.a, lat.b, lat.c))


def uniform_kpoints(
    struct: Structure,
    kpoint_num: Optional[Sequence[int]] = None,
    density: float = 40,
    style: Optional[str] = "Gamma",
) -> Tuple[Kpoints, Tuple[int, int, int], str]:
    """生成均匀 k 点网格。给出 kpoint_num 时直接使用，否则按 density 自动生成。

    返回 (Kpoints 对象, 网格, 规范化后的网格类型)。
    """
    style = normalize_kpoint_style(style)
    if kpoint_num is None:
        mesh = mesh_from_density(struct, density)
    else:
        mesh = tuple(int(n) for n in kpoint_num)
        if len(mesh) != 3 or any(n < 1 for n in mesh):
            raise ValueError(
                f"kpoint_num must be three positive integers, got {kpoint_num!r}"
            )
    if style == "Gamma":
        kpts = Kpoints.gamma_automatic(kpts=mesh)
    else:
        kpts = Kpoints.monkhorst_automatic(kpts=mesh)
    return kpts, mesh, style


def parse_kpath(kpath: str) -> List[List[str]]:
    """解析能带路径字符串。

    用 ',' 或 '|' 断开路径，例如 "GXWKGLUWLK,UX" 或 "GXWKGLUWLK|UX"；
    标签可带数字，例如 "GXY1Z"。每一段至少需要两个高对称点。
    """
    text = kpath.replace("|", ",").replace(" ", "")
    if not text or any(part == "" for part in text.split(",")):
        raise ValueError(f"Invalid kpath {kpath!r}: empty segment")
    segments = parse_path_string(text)
    for seg in segments:
        if len(seg) < 2:
            raise ValueError(
                f"Invalid kpath {kpath!r}: every segment needs at least two points, got {seg}"
            )
    return segments


def line_kpoints(
    struct: Structure, kpath: Optional[str] = None, n_kpoints: int = 16
) -> Kpoints:
    """生成 line-mode KPOINTS。kpath 为 None 时用 pymatgen 自动生成的高对称路径。"""
    if n_kpoints is None or n_kpoints < 2:
        raise ValueError(f"n_kpoints must be at least 2, got {n_kpoints!r}")

    if kpath is None:
        from pymatgen.symmetry.bandstructure import HighSymmKpath

        kpath_obj = HighSymmKpath(struct)
        if kpath_obj.kpath is None:
            raise ValueError("Failed to generate k-path for the structure")
        return Kpoints.automatic_linemode(n_kpoints, kpath_obj)

    segments = parse_kpath(kpath)
    bandpath = struct.to_ase_atoms().cell.bandpath(npoints=0, eps=1e-2)
    special_points = bandpath.special_points
    unknown = sorted({p for seg in segments for p in seg if p not in special_points})
    if unknown:
        raise ValueError(
            f"Unknown k-point label(s) {unknown} for this lattice; "
            f"available labels: {sorted(special_points)}"
        )

    # line mode 中每个线段写成一对端点；断开处不相连
    points, labels = [], []
    for seg in segments:
        for start, end in zip(seg[:-1], seg[1:]):
            points.extend([special_points[start], special_points[end]])
            labels.extend([start, end])

    return Kpoints(
        comment="User specified k-path",
        style=Kpoints.supported_modes.Line_mode,
        num_kpts=n_kpoints,
        kpts=points,
        labels=labels,
        coord_type="Reciprocal",
    )


def hse_band_kpoints(ibzkpt: Kpoints, path: Kpoints) -> Kpoints:
    """混成泛函能带用的 KPOINTS：SCF 的不可约 k 点（原权重）+ 权重为 0 的能带路径点。

    path 是 line_kpoints() 生成的 line-mode KPOINTS：每两个点是一段的起点和终点，
    每段取 path.num_kpts 个点（含两端），相邻段在接点处重复，pymatgen 据此拆分能带分支。
    """
    if path.style != Kpoints.supported_modes.Line_mode:
        raise ValueError("path must be a line-mode KPOINTS")
    if ibzkpt.kpts_weights is None:
        raise ValueError("IBZKPT has no k-point weights")
    n = int(path.num_kpts)
    path_points, path_labels = [], []
    for i in range(0, len(path.kpts), 2):
        start, end = np.array(path.kpts[i], dtype=float), np.array(path.kpts[i + 1], dtype=float)
        for j in range(n):
            path_points.append(start + (end - start) * j / (n - 1))
            if j == 0:
                path_labels.append(path.labels[i])
            elif j == n - 1:
                path_labels.append(path.labels[i + 1])
            else:
                path_labels.append("")
    kpts = [np.array(k, dtype=float) for k in ibzkpt.kpts] + path_points
    weights = [float(w) for w in ibzkpt.kpts_weights] + [0.0] * len(path_points)
    # 无标签的点用空字符串：pymatgen 会把 None 原样写成 "None"
    labels = [""] * len(ibzkpt.kpts) + path_labels
    return Kpoints(
        comment="SCF k-points (IBZKPT) + zero-weight band path",
        style=Kpoints.supported_modes.Reciprocal,
        num_kpts=len(kpts),
        kpts=kpts,
        kpts_weights=weights,
        labels=labels,
        coord_type="Reciprocal",
    )
