# -*- coding: utf-8 -*-
"""路径统一校验模块（读 / 写场景共用同一套逻辑，不各自发明规则）。

职责（对应安全写盘判定状态流的前三步）：
1. 路径越界防御：只接受相对路径；含 ".."、绝对路径、盘符 / UNC、
   解析后超出 project_root 一律硬拒绝（PATH_TRAVERSAL）。
2. 黑名单硬拦截：命中 readonly_blacklist 目录或 readonly_extensions 后缀
   即拒绝，读 / 写场景一视同仁（BLACKLIST_LOCKED）。黑名单 =
   配置文件条目 ∪ 本模块硬编码系统黑名单（即使误改配置也会强制合并拦截）。
   唯一例外是 check_internal_read_path（工具内部读取工程配置数据文件的
   校验变体）：目录黑名单与越界照旧硬拦截，只读后缀条目放行——其语义
   是"不可写"而非"不可读"（inspect_hardware_config 需读 .ioc 内容）；
   对外的 read_source / check_read_path 语义不变。
3. 白名单判定：供写场景与写入权限分级使用；读场景只做分级标注、不做拦截，
   因为黑名单已经挡住不可信区域，白名单之外的项目内文件允许只读查看。

错误码与《MCP架构骨架与接口规范》第五节状态流一致。
本模块只做路径计算与判断，自身不读文件内容（分级时读文件标记除外）。
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from .encoding_utils import has_user_code_marker

# ---- 错误码（与规范状态流一致）----
ERROR_PATH_TRAVERSAL = "PATH_TRAVERSAL"        # 含 ".." / 绝对路径 / 解析越界
ERROR_BLACKLIST_LOCKED = "BLACKLIST_LOCKED"    # 命中黑名单目录或只读后缀
ERROR_NOT_IN_WRITABLE_DIRS = "NOT_IN_WRITABLE_DIRS"  # 写场景：不在白名单
ERROR_FILE_NOT_FOUND = "FILE_NOT_FOUND"
ERROR_NOT_A_FILE = "NOT_A_FILE"

# 写入权限分级
FULL_WRITE = "FULL_WRITE"
USER_CODE_ONLY = "USER_CODE_ONLY"
READ_ONLY = "READ_ONLY"

# 硬编码系统黑名单：与用户配置 readonly_blacklist 在内存中合并后统一拦截。
# 依据规范模板：Keil 构建产物 / 厂商库 / 版本目录永不开放写入。
# .ai_backup 为 safe_editor 回滚快照树（apply 时按 plan 生成）：备份不作为
# 任何工具的数据源，也不可作为编辑目标，故与系统黑名单同级硬拦截。
SYSTEM_READONLY_BLACKLIST: tuple[str, ...] = (
    "Drivers",
    "Middlewares",
    "RTE",
    "Objects",
    "Listings",
    "DebugConfig",
    "MDK-ARM",
    ".ai_backup",
)

# 只读后缀（系统级硬编码，配置可额外追加）。*.bak* 子串通配拦住 main.c.bak、
# xxx.bak2、xxx.bak_orig 等一切备份文件：与 list_project_structure 的 .bak
# 剔除约定一致——备份文件既不进源码清单，也不允许被读取或写入。
SYSTEM_READONLY_EXTENSIONS: tuple[str, ...] = (".ioc", ".uvprojx", ".uvoptx", ".uvguix", "*.bak*")


@dataclass
class PathDecision:
    """路径校验结果。allowed=False 时 error_code 与 reason 必有值。"""

    allowed: bool
    rel_path: str = ""            # 归一化后的相对路径（正斜杠），拒绝时为空
    abs_path: str = ""            # 解析后的绝对路径
    error_code: str | None = None
    reason: str = ""              # 中文明确拒绝原因
    matched_entry: str = ""       # 命中的黑名单条目（便于报告）
    write_mode: str | None = None  # 权限分级（allowed 时给出）
    details: dict = field(default_factory=dict)


class PathRejected(Exception):
    """路径校验拒绝异常，供需要抛错语义的调用方使用。"""

    def __init__(self, error_code: str, reason: str, matched_entry: str = ""):
        super().__init__(f"[{error_code}] {reason}")
        self.error_code = error_code
        self.reason = reason
        self.matched_entry = matched_entry


# --------------------------------------------------------------------------
# 路径归一化与越界防御
# --------------------------------------------------------------------------

def normalize_rel_path(rel_path: str) -> str:
    """把输入路径归一化为"相对工程根、正斜杠"的形式。

    拒绝：绝对路径（盘符 / UNC / 以 / 或 \\ 开头）、含 ".." 组件、空路径。
    兼容正斜杠与反斜杠混写；"." 组件被忽略；连续分隔符折叠。
    返回归一化相对路径（如 "Core/Src/main.c"）。
    拒绝时抛 PathRejected(ERROR_PATH_TRAVERSAL)。
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PathRejected(ERROR_PATH_TRAVERSAL, "rel_path 为空，必须是相对工程根的路径")
    raw = rel_path.strip()

    # 用 Windows 语义解析（本工具面向 Keil/Windows 工程），盘符、UNC、根均拒绝
    p = PureWindowsPath(raw)
    if p.drive or p.root or p.is_absolute():
        raise PathRejected(
            ERROR_PATH_TRAVERSAL,
            f"rel_path 必须是相对路径，收到绝对路径或带盘符/根的路径: {rel_path!r}",
        )

    parts: list[str] = []
    for seg in p.parts:
        if seg == "..":
            raise PathRejected(
                ERROR_PATH_TRAVERSAL,
                f"rel_path 含 '..' 组件，疑似路径穿越攻击: {rel_path!r}",
            )
        if seg in (".", "", "/"):
            continue
        parts.append(seg)
    if not parts:
        raise PathRejected(ERROR_PATH_TRAVERSAL, f"rel_path 归一化后为空: {rel_path!r}")
    return "/".join(parts)


def resolve_inside_root(project_root: str | Path, rel_norm: str) -> Path:
    """把归一化相对路径解析为绝对路径，并确认仍在工程根内。

    双保险：归一化阶段已拒绝 ".."，此处再用 resolve() 后的前缀包含关系
    防御符号链接、大小写差异等边界情形。
    """
    root = Path(project_root).resolve()
    abs_p = (root / rel_norm.replace("/", os.sep)).resolve()
    if abs_p == root or not abs_p.is_relative_to(root):
        raise PathRejected(
            ERROR_PATH_TRAVERSAL,
            f"路径解析后超出工程根目录: {rel_norm!r} -> {abs_p!s}",
        )
    return abs_p


# --------------------------------------------------------------------------
# 黑名单 / 白名单条目匹配
# --------------------------------------------------------------------------

def _norm_entry(entry: str) -> str:
    """归一化配置条目：反斜杠转正斜杠、去首尾斜杠、转小写（Windows 不区分大小写）。"""
    e = str(entry).strip().replace("\\", "/")
    return e.strip("/").lower()


def _entry_is_wildcard(entry_norm: str) -> bool:
    return any(c in entry_norm for c in "*?[")


def match_dir_entry(rel_norm: str, entry: str) -> bool:
    """判断相对路径是否命中一个目录型条目。

    - 普通条目（如 "Drivers"、"MDK-ARM/Objects"）：命中条件为
      rel 恰为该目录，或位于该目录之下（前缀匹配整段路径，避免 "DriverX" 误伤）。
    - 通配条目（含 * ? [）：对整条 rel 与每一段目录做 fnmatch 匹配。
    """
    rel_l = rel_norm.lower()
    e = _norm_entry(entry)
    if not e:
        return False
    if _entry_is_wildcard(e):
        if fnmatch.fnmatchcase(rel_l, e):
            return True
        return any(fnmatch.fnmatchcase(seg, e) for seg in rel_l.split("/"))
    if rel_l == e or rel_l.startswith(e + "/"):
        return True
    return False


def match_extension_entry(rel_norm: str, entry: str) -> bool:
    """判断相对路径是否命中一个只读后缀条目。

    - ".xxx" 形式：与最后一段后缀精确比较（大小写不敏感）；
    - "*.xxx" 等通配形式：对文件名做 fnmatch。
    """
    e = _norm_entry(entry)
    if not e:
        return False
    name = PureWindowsPath(rel_norm).name.lower()
    if _entry_is_wildcard(e):
        return fnmatch.fnmatchcase(name, e)
    suffix = PureWindowsPath(rel_norm).suffix.lower()
    return bool(suffix) and suffix == (e if e.startswith(".") else "." + e)


def _merge_blacklist(readonly_blacklist) -> list[str]:
    """配置黑名单 ∪ 系统硬编码黑名单（合并去重，保持顺序：系统条目在前）。"""
    merged = list(SYSTEM_READONLY_BLACKLIST)
    for e in readonly_blacklist or []:
        ne = _norm_entry(e)
        if ne and ne not in [m.lower() for m in merged]:
            merged.append(str(e))
    return merged


def _merge_ext_blacklist(readonly_extensions) -> list[str]:
    merged = list(SYSTEM_READONLY_EXTENSIONS)
    for e in readonly_extensions or []:
        ne = _norm_entry(e)
        if ne and ne not in [m.lower() for m in merged]:
            merged.append(str(e))
    return merged


# --------------------------------------------------------------------------
# 写入权限分级（list_project_structure 与写场景状态流共用）
# --------------------------------------------------------------------------

def _in_dir_list(rel_norm: str, dirs) -> str | None:
    """返回命中的目录条目（writable_dirs / guarded_user_code_dirs），未命中返回 None。"""
    for d in dirs or []:
        if match_dir_entry(rel_norm, d):
            return str(d)
    return None


def grade_write_mode(
    project_root: str | Path,
    rel_norm: str,
    *,
    readonly_blacklist=None,
    readonly_extensions=None,
    writable_dirs=None,
    guarded_user_code_dirs=None,
    file_bytes: bytes | None = None,
) -> tuple[str, dict]:
    """按统一规则给一个归一化相对路径定写入权限分级。

    分级顺序（高→低优先级）：
      1. 命中 readonly_blacklist 目录或 readonly_extensions 后缀 -> READ_ONLY
      2. 位于 guarded_user_code_dirs -> USER_CODE_ONLY（强制，防 CubeMX 重生成清空）
      3. 位于 writable_dirs：
           - 文件不存在（新建）或不含 "/* USER CODE BEGIN" -> FULL_WRITE
           - 含标记 -> USER_CODE_ONLY
      4. 均不命中 -> READ_ONLY（保守只读）

    file_bytes 允许调用方传入已读的文件原始字节；未传且文件存在时本函数自行读取。
    返回 (mode, info)；info 含命中条目与标记检测结果。
    """
    info: dict = {}
    black = _merge_blacklist(readonly_blacklist)
    exts = _merge_ext_blacklist(readonly_extensions)

    for e in black:
        if match_dir_entry(rel_norm, e):
            return READ_ONLY, {"hit_blacklist_dir": e}
    for e in exts:
        if match_extension_entry(rel_norm, e):
            return READ_ONLY, {"hit_readonly_extension": e}

    guarded_hit = _in_dir_list(rel_norm, guarded_user_code_dirs)
    if guarded_hit is not None:
        return USER_CODE_ONLY, {"hit_guarded_dir": guarded_hit}

    writable_hit = _in_dir_list(rel_norm, writable_dirs)
    if writable_hit is not None:
        marker = None
        if file_bytes is None:
            abs_p = resolve_inside_root(project_root, rel_norm)
            if abs_p.is_file():
                file_bytes = abs_p.read_bytes()
        if file_bytes is None:
            # 文件尚不存在（新建文件）→ FULL_WRITE
            marker = False
            info["file_exists"] = False
        else:
            info["file_exists"] = True
            marker = has_user_code_marker(file_bytes)
        info["has_user_code_marker"] = marker
        info["hit_writable_dir"] = writable_hit
        return (USER_CODE_ONLY if marker else FULL_WRITE), info

    return READ_ONLY, {"reason": "不在 writable_dirs / guarded_user_code_dirs / 黑名单任何分类中，保守只读"}


# --------------------------------------------------------------------------
# 读 / 写统一校验入口
# --------------------------------------------------------------------------

def _normalize_and_block_dirs(project_root, rel_path, profile):
    """读校验公共前段：归一化 + 越界防御 + 目录黑名单硬拦截。

    返回 (rel_norm, abs_p, decision)：decision 非 None 表示已拒绝
    （路径越界或命中目录黑名单），调用方直接透传，不再继续。
    """
    try:
        rel_norm = normalize_rel_path(rel_path)
        abs_p = resolve_inside_root(project_root, rel_norm)
    except PathRejected as e:
        return None, None, PathDecision(
            False, error_code=e.error_code, reason=e.reason,
            matched_entry=e.matched_entry)

    black = _merge_blacklist(_get(profile, "readonly_blacklist"))
    for e in black:
        if match_dir_entry(rel_norm, e):
            return None, None, PathDecision(
                False,
                rel_path=rel_norm,
                abs_path=str(abs_p),
                error_code=ERROR_BLACKLIST_LOCKED,
                reason=f"路径命中只读黑名单目录条目 {e!r}（黑名单对读/写一律硬拦截）",
                matched_entry=e,
                write_mode=READ_ONLY,
            )
    return rel_norm, abs_p, None


def check_read_path(project_root, rel_path, profile) -> PathDecision:
    """读场景统一校验：归一化 + 越界防御 + 黑名单硬拦截（白名单不拦截读）。

    profile 为 profile_store.load_profile 的结果（dict 或 Profile 对象）。
    通过时附带 write_mode 分级。
    """
    rel_norm, abs_p, rejected = _normalize_and_block_dirs(project_root, rel_path, profile)
    if rejected is not None:
        return rejected

    black = _merge_blacklist(_get(profile, "readonly_blacklist"))
    exts = _merge_ext_blacklist(_get(profile, "readonly_extensions"))
    for e in exts:
        if match_extension_entry(rel_norm, e):
            return PathDecision(
                False,
                rel_path=rel_norm,
                abs_path=str(abs_p),
                error_code=ERROR_BLACKLIST_LOCKED,
                reason=f"路径命中只读后缀条目 {e!r}（黑名单对读/写一律硬拦截）",
                matched_entry=e,
                write_mode=READ_ONLY,
            )

    mode, info = grade_write_mode(
        project_root,
        rel_norm,
        readonly_blacklist=black,
        readonly_extensions=exts,
        writable_dirs=_get(profile, "writable_dirs"),
        guarded_user_code_dirs=_get(profile, "guarded_user_code_dirs"),
    )
    return PathDecision(True, rel_path=rel_norm, abs_path=str(abs_p), write_mode=mode,
                        details=info)


def check_internal_read_path(project_root, rel_path, profile) -> PathDecision:
    """工具内部读取工程配置 / 数据文件的校验变体（inspect_hardware_config 读 .ioc 用）。

    与 check_read_path 的差异：只读后缀条目（.ioc / .uvprojx 等）在此放行——
    它们的语义是"不可写"而非"不可读"（黑名单只读 ≠ 不可读）。例外是备份
    文件（*.bak* 通配）：备份不作为任何工具的数据源，本入口同样拒绝。
    外部工具 read_source 仍走 check_read_path，对用户保持只读后缀不可读的
    语义不变。路径越界防御与目录黑名单（Drivers / MDK-ARM 等）在本入口
    同样硬拦截。放行时 write_mode 仍按 grade_write_mode 给出
    （只读后缀 → READ_ONLY），details 里保留命中条目便于上报。
    """
    rel_norm, abs_p, rejected = _normalize_and_block_dirs(project_root, rel_path, profile)
    if rejected is not None:
        return rejected

    exts = _merge_ext_blacklist(_get(profile, "readonly_extensions"))
    for e in exts:
        if match_extension_entry(rel_norm, e):
            if "bak" in e.lower():
                # 备份文件连内部读取也拒绝：绝不作为任何工具的数据源
                return PathDecision(
                    False,
                    rel_path=rel_norm,
                    abs_path=str(abs_p),
                    error_code=ERROR_BLACKLIST_LOCKED,
                    reason=f"路径命中备份文件通配条目 {e!r}（备份不参与任何读取与输出）",
                    matched_entry=e,
                    write_mode=READ_ONLY,
                )
            break  # 其余只读后缀（.ioc 等）放行内部读取

    black = _merge_blacklist(_get(profile, "readonly_blacklist"))
    mode, info = grade_write_mode(
        project_root,
        rel_norm,
        readonly_blacklist=black,
        readonly_extensions=exts,
        writable_dirs=_get(profile, "writable_dirs"),
        guarded_user_code_dirs=_get(profile, "guarded_user_code_dirs"),
    )
    return PathDecision(True, rel_path=rel_norm, abs_path=str(abs_p), write_mode=mode,
                        details=info)


def check_write_path(project_root, rel_path, profile) -> PathDecision:
    """写场景统一校验：读检查全部通过后，额外要求命中 writable_dirs /
    guarded_user_code_dirs，否则 NOT_IN_WRITABLE_DIRS（与状态流第 3 步一致）。
    guarded 命中时写模式强制 USER_CODE_ONLY。
    """
    dec = check_read_path(project_root, rel_path, profile)
    if not dec.allowed:
        return dec
    rel_norm = dec.rel_path
    if _in_dir_list(rel_norm, _get(profile, "guarded_user_code_dirs")) is not None:
        dec.write_mode = USER_CODE_ONLY
        return dec
    if _in_dir_list(rel_norm, _get(profile, "writable_dirs")) is not None:
        # 分级已在 check_read_path 算好（FULL_WRITE / USER_CODE_ONLY）
        return dec
    return PathDecision(
        False,
        rel_path=rel_norm,
        abs_path=dec.abs_path,
        error_code=ERROR_NOT_IN_WRITABLE_DIRS,
        reason="路径不在 writable_dirs / guarded_user_code_dirs 内，禁止写入；"
               "如需开放请先经用户确认更新工程画像配置",
    )


# --------------------------------------------------------------------------
# 构建产物读取变体（read_build_log 专用）：Keil 构建日志 / 链接器 .map 的
# 专属数据源校验。日志与 .map 天然产出在 MDK-ARM / Objects / Listings 这些
# 系统黑名单目录下，check_read_path / check_internal_read_path 都无法读到；
# 本变体在"越界与备份照拒"的前提下仅对产物后缀放行（分级语义见函数 docstring）。
BUILD_ARTIFACT_EXTENSIONS: tuple[str, ...] = (".log", ".htm", ".html", ".map")
# 系统黑名单中属于"Keil 构建输出目录"的条目（_norm_entry 归一化后小写比较）
BUILD_ARTIFACT_DIRS: tuple[str, ...] = ("mdk-arm", "objects", "listings")

# 本变体专属错误码：非构建产物后缀（防止借构建产物入口读出源码/配置）
ERROR_NOT_BUILD_ARTIFACT = "NOT_BUILD_ARTIFACT"


def check_build_artifact_path(project_root, rel_path, profile) -> PathDecision:
    """工具内部读取 Keil 构建产物（构建日志 / 链接器 .map）的校验变体。

    读路径语义分层（由严到宽，任务 6 已建前两级）：
      check_read_path           —— 外部读：黑名单目录与只读后缀全拦
      check_internal_read_path  —— 工具读工程配置数据（.ioc 等）：只读后缀放行
      check_build_artifact_path —— 工具读构建产物（.log/.htm/.map）：构建输出
                                   目录（MDK-ARM/Objects/Listings）内的产物
                                   后缀放行

    本变体规则：
    1. 越界 / 穿越防御照旧（normalize_rel_path + resolve_inside_root 双保险）；
    2. 仅接受构建产物后缀（.log / .htm / .html / .map），其余后缀一律拒
       （NOT_BUILD_ARTIFACT）——构建产物目录绝不借本入口读出源码或配置；
    3. 备份文件（*.bak*）照拒：备份不作为任何工具的数据源；
    4. 目录黑名单逐条判定：命中的条目若恰为构建输出目录（MDK-ARM /
       Objects / Listings）则放行产物文件（语义同只读后缀放行："不可写"
       ≠ "不可读"）；其余条目（Drivers / Middlewares / RTE / DebugConfig
       与用户配置追加条目）照旧硬拦截——用户自定义黑名单不因本入口放宽；
    5. 非黑名单目录下的产物后缀（用户自定义日志位置）正常放行。
    放行时 write_mode 恒为 READ_ONLY（构建产物永不可写）。
    """
    try:
        rel_norm = normalize_rel_path(rel_path)
        abs_p = resolve_inside_root(project_root, rel_norm)
    except PathRejected as e:
        return PathDecision(False, error_code=e.error_code, reason=e.reason,
                            matched_entry=e.matched_entry)

    name_l = PureWindowsPath(rel_norm).name.lower()
    if ".bak" in name_l:
        return PathDecision(
            False,
            rel_path=rel_norm,
            abs_path=str(abs_p),
            error_code=ERROR_BLACKLIST_LOCKED,
            reason="路径命中备份文件通配条目 '*.bak*'（备份不参与任何读取与输出）",
            matched_entry="*.bak*",
            write_mode=READ_ONLY,
        )

    suffix = PureWindowsPath(rel_norm).suffix.lower()
    if suffix not in BUILD_ARTIFACT_EXTENSIONS:
        return PathDecision(
            False,
            rel_path=rel_norm,
            abs_path=str(abs_p),
            error_code=ERROR_NOT_BUILD_ARTIFACT,
            reason=f"构建产物读取仅限 {' / '.join(BUILD_ARTIFACT_EXTENSIONS)} 文件，"
                   f"收到后缀 {suffix!r}（构建目录不借本入口读出源码/配置）",
            write_mode=READ_ONLY,
        )

    black = _merge_blacklist(_get(profile, "readonly_blacklist"))
    for e in black:
        if match_dir_entry(rel_norm, e):
            if _norm_entry(e) in BUILD_ARTIFACT_DIRS:
                continue  # 构建输出目录内的产物文件放行
            return PathDecision(
                False,
                rel_path=rel_norm,
                abs_path=str(abs_p),
                error_code=ERROR_BLACKLIST_LOCKED,
                reason=f"路径命中只读黑名单目录条目 {e!r}（黑名单对读/写一律硬拦截）",
                matched_entry=e,
                write_mode=READ_ONLY,
            )

    return PathDecision(True, rel_path=rel_norm, abs_path=str(abs_p),
                        write_mode=READ_ONLY)


# M2 register_keil_source 专属错误码：目标不是本工程画像授权的编译清单文件
ERROR_UVPROJX_NOT_AUTHORIZED = "UVPROJX_NOT_AUTHORIZED"


def _profile_uvprojx_path(profile) -> str:
    """取画像的 project.uvprojx_path（兼容 dict 与 Profile dataclass 两种形态）。

    注意不能复用本模块 _get：它先查 write_policy 段，而 uvprojx_path 在
    project 段下，dict 形态时 _get 永远取不到。
    """
    if profile is None:
        return ""
    if isinstance(profile, dict):
        proj = profile.get("project") or {}
        return str(proj.get("uvprojx_path") or "")
    return str(getattr(profile, "uvprojx_path", "") or "")


def check_uvprojx_write_path(project_root, rel_path, profile) -> PathDecision:
    """写路径第 4 级：.uvprojx 编译清单的受控写入校验（M2 register_keil_source 专用）。

    读路径已有三级分层（check_read_path / check_internal_read_path /
    check_build_artifact_path，见各 docstring）；写路径原本只有 check_write_path
    一级，而 .uvprojx 命中系统只读后缀 + 通常位于 MDK-ARM 黑名单目录，对它
    check_write_path 必拒——这是有意设计：普通写盘工具不允许碰编译清单。
    register_keil_source 是唯一被授权改写 .uvprojx 的工具，本变体为其开受控
    口子，规则比"白名单目录"更严：
    1. 越界 / 穿越防御照旧（normalize_rel_path + resolve_inside_root 双保险）；
    2. rel_path 必须与画像 project.uvprojx_path 归一化后完全一致——每份工程
       画像只有"编译清单最高真相源"这一个文件可写；其余任何 .uvprojx /
       .uvoptx / .uvguix / *.bak* 与黑名单目录内文件一律拒绝；
    3. 配置的 uvprojx_path 自身非法（含 ".." / 绝对路径）视为画像配置错误拒绝。
    放行时 write_mode=FULL_WRITE，details.authorized_uvprojx=True 供上报区分。
    """
    try:
        rel_norm = normalize_rel_path(rel_path)
        abs_p = resolve_inside_root(project_root, rel_norm)
    except PathRejected as e:
        return PathDecision(False, error_code=e.error_code, reason=e.reason,
                            matched_entry=e.matched_entry)

    uv_rel = _profile_uvprojx_path(profile)
    if not uv_rel.strip():
        return PathDecision(
            False, rel_path=rel_norm, abs_path=str(abs_p),
            error_code=ERROR_UVPROJX_NOT_AUTHORIZED,
            reason="工程画像缺少 project.uvprojx_path，无法确认编译清单位置，拒绝写入",
            write_mode=READ_ONLY,
        )
    try:
        auth_norm = normalize_rel_path(uv_rel)
    except PathRejected as e:
        return PathDecision(
            False, rel_path=rel_norm, abs_path=str(abs_p),
            error_code=ERROR_UVPROJX_NOT_AUTHORIZED,
            reason=f"工程画像 project.uvprojx_path 非法（{e.reason}），拒绝写入",
            write_mode=READ_ONLY,
        )
    if rel_norm.lower() != auth_norm.lower():
        return PathDecision(
            False, rel_path=rel_norm, abs_path=str(abs_p),
            error_code=ERROR_UVPROJX_NOT_AUTHORIZED,
            reason=f"路径 {rel_norm!r} 不是本工程画像授权的编译清单文件"
                   f"（仅 {auth_norm!r} 可经本入口写入；其余 .uvprojx/.uvoptx/"
                   ".uvguix/备份文件一律只读）",
            matched_entry=auth_norm,
            write_mode=READ_ONLY,
        )
    return PathDecision(True, rel_path=rel_norm, abs_path=str(abs_p),
                        write_mode=FULL_WRITE,
                        details={"authorized_uvprojx": True})


# --------------------------------------------------------------------------
def _get(profile, key, default=None):
    """兼容 dict 与 dataclass 两种 profile 形态取字段。"""
    if profile is None:
        return default
    if isinstance(profile, dict):
        wp = profile.get("write_policy") or {}
        if key in wp:
            return wp[key]
        return profile.get(key, default)
    return getattr(profile, key, default)
