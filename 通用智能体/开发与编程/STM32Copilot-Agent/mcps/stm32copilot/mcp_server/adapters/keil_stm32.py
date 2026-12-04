# -*- coding: utf-8 -*-
"""Keil MDK (uvprojx) 工程适配器。

要点：
- 源文件清单只来自 .uvprojx 的 <Group>/<File> 编译节点，绝不递归扫描目录发现源码；
- <FilePath> 是相对 .uvprojx 所在目录的路径（Windows 反斜杠或正斜杠混用），
  统一解析为相对工程根的正斜杠路径；文件名可含括号等特殊字符（如
  "linggou(z).uvprojx"），全程不用正则匹配文件名；
- 库类型：Drivers/ 下存在 *_HAL_Driver 目录或 USE_HAL_DRIVER 宏 → HAL；
  StdPeriph 目录或 USE_STDPERIPH_DRIVER 宏 → SPL；两者并存 → MIXED；
  仅有 LL 驱动文件 → LL；均无 → UNKNOWN。
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

from .base import AdapterInfo, BuildTarget, ProjectAdapter, SourceFile

# 定位 .uvprojx / .ioc 时剪枝的目录（只影响"找配置文件"，与源码列举无关）
_LOCATE_SKIP_DIRS = {".git", "objects", "listings", "rte", "debugconfig", "backup"}

_SPL_HINT_DIRS = ("libraries",)  # SPL 工程常见库名目录（Keil RTE 模板）


def walk_files(project_root: str | Path, suffix: str, max_files: int = 5000) -> list[Path]:
    """在工程内查找指定后缀文件（带剪枝与上限保护），返回 Path 列表。

    仅用于定位 .uvprojx / .ioc 这类"配置文件"；list_project_structure 的
    源码列举不走本函数（红线）。
    """
    root = Path(project_root)
    out: list[Path] = []
    suffix_l = suffix.lower()
    for dirpath, dirnames, filenames in os.walk(root):
        # 原地修改 dirnames 实现剪枝
        dirnames[:] = [d for d in dirnames if d.lower() not in _LOCATE_SKIP_DIRS]
        for fn in filenames:
            if fn.lower().endswith(suffix_l):
                out.append(Path(dirpath) / fn)
                if len(out) >= max_files:
                    return out
    return out


def _to_rel_posix(project_root: Path, base_dir: Path, raw_path: str) -> tuple[str, bool]:
    """把 .uvprojx 内的原始路径（相对 uvprojx 目录）转为相对工程根的正斜杠路径。

    返回 (rel_path, inside_root)。越出工程根时 inside_root=False 且 rel_path
    以 ../ 开头（保留供告警，不做静默截断）。
    """
    joined = Path(base_dir) / raw_path.strip().replace("\\", "/")
    norm = os.path.normpath(str(joined))
    try:
        rel = os.path.relpath(norm, str(project_root))
    except ValueError:  # Windows 跨盘符时 relpath 抛错
        return norm.replace("\\", "/"), False
    inside = not rel.startswith("..")
    return rel.replace("\\", "/"), inside


def detect_library_type(project_root: str | Path, defines=None) -> str:
    """库类型识别：HAL / SPL / LL / MIXED / UNKNOWN。

    目录证据 + 编译宏证据并存任一即判，两者同时成立时输出 MIXED。
    """
    root = Path(project_root)
    hal = spl = ll = False

    for base in ("Drivers", "Libraries"):
        d = root / base
        if not d.is_dir():
            continue
        for sub in d.iterdir():
            if not sub.is_dir():
                continue
            n = sub.name.lower()
            if n.endswith("_hal_driver"):
                hal = True
                # LL 驱动以 stm32*_ll_*.c 形式与 HAL 同库存放
                if any(sub.glob("Src/stm32*_ll_*.c")) or any(sub.glob("stm32*_ll_*.c")):
                    ll = True
            if "stdperiph" in n:
                spl = True

    def_macros = {str(d).strip().upper() for d in (defines or []) if str(d).strip()}
    if "USE_HAL_DRIVER" in def_macros:
        hal = True
    if "USE_STDPERIPH_DRIVER" in def_macros:
        spl = True

    if hal and spl:
        return "MIXED"
    if hal:
        return "HAL"
    if spl:
        return "SPL"
    if ll:
        return "LL"
    return "UNKNOWN"


class KeilAdapter(ProjectAdapter):
    """Keil MDK uvprojx 适配器。uvprojx_path 相对工程根（正/反斜杠均可）。"""

    def __init__(self, project_root: str | Path, uvprojx_path: str | Path):
        self.project_root = Path(project_root).resolve()
        p = Path(uvprojx_path)
        if not p.is_absolute():
            p = self.project_root / uvprojx_path
        self.uvprojx_path = p.resolve()

    # ---- ProjectAdapter 接口 ------------------------------------------------

    @classmethod
    def detect(cls, project_root: str) -> AdapterInfo:
        cands = walk_files(project_root, ".uvprojx")
        rels = []
        try:
            root = Path(project_root).resolve()
            for c in cands:
                rels.append(os.path.relpath(str(c), str(root)).replace("\\", "/"))
        except ValueError:
            rels = [str(c) for c in cands]
        return AdapterInfo(
            supported=bool(cands),
            evidence=rels[0] if rels else "",
            candidates=rels,
        )

    def parse_build_targets(self) -> list[BuildTarget]:
        tree = ET.parse(self.uvprojx_path)  # XML 声明自带编码，含中文/括号均安全
        root_el = tree.getroot()
        targets: list[BuildTarget] = []
        uvprojx_dir = self.uvprojx_path.parent

        for t_el in root_el.iter("Target"):
            name = (t_el.findtext("TargetName") or "").strip()
            bt = BuildTarget(name=name)

            # 芯片型号取 <Device> 原文，不做猜测
            tco = t_el.find("TargetOption/TargetCommonOption")
            if tco is not None:
                bt.device = (tco.findtext("Device") or "").strip()
                bt.vendor = (tco.findtext("Vendor") or "").strip()

            # 编译器选项：Include Paths 与全局预定义宏
            cads = t_el.find("TargetOption/TargetArmAds/Cads")
            if cads is not None:
                vc = cads.find("VariousControls")
                if vc is not None:
                    inc_raw = vc.findtext("IncludePath") or ""
                    for item in inc_raw.split(";"):
                        item = item.strip()
                        if not item:
                            continue
                        rel, inside = _to_rel_posix(self.project_root, uvprojx_dir, item)
                        if inside:
                            bt.include_paths.append(rel)
                        else:  # 工程外的绝对/相对包含路径原样保留
                            bt.include_paths.append(item.replace("\\", "/"))
                    def_raw = vc.findtext("Define") or ""
                    bt.defines = [d.strip() for d in def_raw.split(",") if d.strip()]

            # 编译清单：Groups/Group/Files/File
            for g_el in t_el.iter("Group"):
                gname = (g_el.findtext("GroupName") or "").strip()
                files: list[SourceFile] = []
                files_el = g_el.find("Files")
                if files_el is not None:
                    for f_el in files_el.iter("File"):
                        fname = (f_el.findtext("FileName") or "").strip()
                        fpath = (f_el.findtext("FilePath") or "").strip()
                        ftype_raw = (f_el.findtext("FileType") or "0").strip()
                        try:
                            ftype = int(ftype_raw)
                        except ValueError:
                            ftype = 0
                        rel, inside = _to_rel_posix(self.project_root, uvprojx_dir, fpath)
                        sf = SourceFile(group=gname, name=fname, file_type=ftype,
                                        rel_path=rel)
                        files.append(sf)
                        if not inside:
                            bt.warnings.append(
                                f"文件 {fname!r} 的路径 {fpath!r} 解析后越出工程根"
                                f"（rel={rel}），已按原样保留"
                            )
                bt.groups.append({"name": gname, "files": files})

            targets.append(bt)
        return targets

    # ---- M1 后续工具的钩子（保持 NotImplementedError） -----------------------

    def get_hardware_config(self) -> dict:
        raise NotImplementedError("inspect_hardware_config 工具（M1 后续）实现")

    def parse_build_log(self, log_path: str) -> dict:
        raise NotImplementedError("read_build_log 工具（M1 后续）实现")

    def get_sync_instructions(self) -> str:
        raise NotImplementedError("plan_source_edit 工具（M1 后续）实现")
