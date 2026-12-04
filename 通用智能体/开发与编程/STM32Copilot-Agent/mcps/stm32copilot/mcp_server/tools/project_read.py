# -*- coding: utf-8 -*-
"""工具 2 / 3 / 5：list_project_structure、read_source、get_symbol（纯只读）。

list_project_structure 红线：源文件列举只来自 .uvprojx 生效 Target 的
<Group>/<File> 编译清单节点，严禁对工程根做递归全量扫描来"发现源码"；
唯一的例外是"白名单内新建文件提示"，它只扫描 writable_dirs 与
guarded_user_code_dirs 这几个已确认目录，用于对比编译清单找新增文件，
且过滤一切 .bak 备份文件——绝不把备份当作源码输出。

get_symbol 红线：默认 scope（active_build_and_writable_dirs）= 生效 Target
编译清单内文件 ∪ writable/guarded 目录下实际存在的源文件，编译清单条目
也要过 path_guard 黑名单硬拦截——Drivers/CMSIS/MDK-ARM 等黑名单目录下的
文件绝不进入搜索集合，绝不递归扫描全库。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..adapters.keil_stm32 import KeilAdapter
from ..core import path_guard
from ..core.encoding_utils import (
    decode_with,
    detect_encoding,
    read_source_segment,
    split_source_lines,
)
from ..core.profile_store import ProfileError, load_profile

# 新建文件提示关注的源码后缀
_SOURCE_SUFFIXES = (".c", ".h", ".cpp", ".cxx", ".cc", ".s", ".asm", ".inc")
_NEEDS_KEIL_REGISTRATION = (".c", ".cpp", ".cxx", ".cc", ".s", ".asm")
_UNTRACKED_LIMIT = 200

# get_symbol：scope 默认值哨兵（规范 4.2）与输出上限
_SCOPE_DEFAULT = "active_build_and_writable_dirs"
_MAX_HITS_PER_LIST = 500    # definitions / references 各自的输出上限，防刷屏
_SKIPPED_LIMIT = 100        # skipped_files 输出上限

# get_symbol：symbol_name 只接受合法 C 标识符——空串或含特殊字符的输入
# 会造成 word-boundary 全量误匹配（如空串 \b\b 命中每个词边界）
_C_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# 备份文件一律排除（main.c.bak / xxx.bak2 / *.bak_vfh 等）：文件名含 ".bak" 即剔除。
# 该过滤对编译清单与新文件提示双保险——.bak 不得出现在任何输出中。
_BAK_SUBSTRING = ".bak"


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _load_profile_or_error(project_root: str, profile_file: str | None):
    try:
        return load_profile(project_root, profile_file), None
    except ProfileError as e:
        return None, _err(e.code, e.message)


def _resolve_active_target(adapter: KeilAdapter, profile):
    targets = adapter.parse_build_targets()
    names = [t.name for t in targets]
    if not names:
        return None, None, names
    if profile.active_target in names:
        return targets[names.index(profile.active_target)], targets, names
    return None, targets, names


# --------------------------------------------------------------------------
# 工具 2：list_project_structure
# --------------------------------------------------------------------------

def _grade_file(root: Path, profile, rel_path: str) -> dict:
    """单个文件的存在性与写入权限分级（统一走 path_guard，无独立规则）。"""
    mode, info = path_guard.grade_write_mode(
        root,
        rel_path,
        readonly_blacklist=profile.readonly_blacklist,
        readonly_extensions=profile.readonly_extensions,
        writable_dirs=profile.writable_dirs,
        guarded_user_code_dirs=profile.guarded_user_code_dirs,
    )
    exists = (root / rel_path.replace("/", os.sep)).is_file()
    return {"write_mode": mode, "exists": exists, "grade_info": info}


def _collect_untracked_files(root: Path, profile, compile_set: set[str],
                             include_paths: list[str]) -> tuple[list[dict], bool]:
    """白名单内尚未加入 .uvprojx 的新建文件提示。

    只扫描 writable_dirs ∪ guarded_user_code_dirs（已确认目录，非全工程），
    排除：已在编译清单内的文件、黑名单子目录、文件名含 ".bak" 的备份文件。
    头文件若其父目录已被 Include Path 覆盖，标注"无需挂接"。
    """
    scan_dirs = sorted({*profile.writable_dirs, *profile.guarded_user_code_dirs})
    inc_dirs = {p.lower() for p in include_paths}
    out: list[dict] = []
    truncated = False

    for d in scan_dirs:
        base = root / d.replace("/", os.sep)
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            # 剪枝：黑名单目录与常见非源码目录不进入
            dirnames[:] = [
                x for x in dirnames
                if not any(path_guard.match_dir_entry(
                    os.path.relpath(os.path.join(dirpath, x), str(root)).replace("\\", "/"),
                    e)
                    for e in path_guard.SYSTEM_READONLY_BLACKLIST)
            ]
            for fn in filenames:
                lower = fn.lower()
                if not lower.endswith(_SOURCE_SUFFIXES):
                    continue
                if _BAK_SUBSTRING in lower:
                    continue  # 备份文件绝不作为"新建源码"提示
                abs_f = Path(dirpath) / fn
                rel = os.path.relpath(str(abs_f), str(root)).replace("\\", "/")
                if rel.lower() in compile_set:
                    continue  # 已在编译清单内
                entry = {"rel_path": rel}
                if lower.endswith(_NEEDS_KEIL_REGISTRATION):
                    entry["action"] = "needs_keil_registration"
                    entry["note"] = "新源文件尚未加入 .uvprojx，需在 Keil 中挂接到分组后才会编译"
                else:
                    parent = os.path.dirname(rel).lower()
                    covered = parent in inc_dirs
                    entry["action"] = ("header_covered_by_include_path" if covered
                                       else "header_needs_include_path")
                    entry["note"] = ("头文件已被 Include Path 覆盖，无需挂接" if covered
                                     else "头文件所在目录不在 Include Path 内，包含时会找不到")
                out.append(entry)
                if len(out) >= _UNTRACKED_LIMIT:
                    truncated = True
                    return out, truncated
    return out, truncated


def list_project_structure(
    project_root: str,
    include_headers: bool = True,
    group_filter: str | None = None,
    profile_path: str | None = None,
) -> dict:
    """输出生效 Target 的源文件分组、Include Paths、预定义宏、新建文件提示与权限分级。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    adapter = KeilAdapter(root, profile.uvprojx_path)
    try:
        active, _all_targets, names = _resolve_active_target(adapter, profile)
    except Exception as e:
        return _err("UVPROJX_PARSE_FAILED", f".uvprojx 解析失败（{profile.uvprojx_path}）: {e}")
    if active is None:
        return _err(
            "ACTIVE_TARGET_NOT_FOUND",
            f"配置的 active_target {profile.active_target!r} 不在 .uvprojx 中；"
            f"可用 Target: {names}",
        )
    if len(names) > 1:
        pass  # 多 Target 时仅列生效者，其余名字在 targets 字段中可见

    # 编译清单 → 分组结构（仅生效 Target）；单遍完成过滤、分级与统计
    final_groups: list[dict] = []
    compile_set: set[str] = set()
    by_mode = {"FULL_WRITE": 0, "USER_CODE_ONLY": 0, "READ_ONLY": 0}
    total_files = 0

    for g in active.groups:
        gname = g["name"]
        if group_filter and group_filter.strip():
            # 子串匹配（大小写不敏感），文件名里的括号等特殊字符无正则语义
            if group_filter.strip().casefold() not in gname.casefold():
                continue
        files_final = []
        for sf in g["files"]:
            if not include_headers and sf.file_type == 5:
                # include_headers=False 时剔除文档/头文件类条目（FileType 5）
                continue
            rel = sf.rel_path
            inside_root = not rel.startswith("../")
            if inside_root:
                compile_set.add(rel.lower())
                graded = _grade_file(root, profile, rel)
                mode, exists = graded["write_mode"], graded["exists"]
            else:
                # 工程外条目：不检查存在性，保守 READ_ONLY
                mode, exists = path_guard.READ_ONLY, None
            files_final.append({
                "name": sf.name,
                "rel_path": rel,
                "file_type": sf.file_type,
                "file_type_name": sf.file_type_name,
                "exists": exists,
                "write_mode": mode,
            })
            if inside_root:
                by_mode[mode] = by_mode.get(mode, 0) + 1
                total_files += 1
        final_groups.append({"group_name": gname, "files": files_final})

    untracked, truncated = _collect_untracked_files(
        root, profile, compile_set, active.include_paths)

    result = {
        "ok": True,
        "project_root": str(root),
        "active_target": active.name,
        "targets": names,
        "uvprojx_path": profile.uvprojx_path,
        "groups": final_groups,
        "include_paths": active.include_paths,
        "defines": active.defines,
        "untracked_new_files": untracked,
        "untracked_truncated": truncated,
        "summary": {
            "total_files": total_files,
            "by_write_mode": by_mode,
            "note": "源文件清单仅来自 .uvprojx 生效 Target 的编译清单，未做目录扫描",
        },
    }
    return result


# --------------------------------------------------------------------------
# 工具 3：read_source
# --------------------------------------------------------------------------

def read_source(
    project_root: str,
    rel_path: str,
    start_line: int = 1,
    end_line: int | None = None,
    profile_path: str | None = None,
) -> dict:
    """按真实行号读取工程内源码片段，附编码 / 换行 / USER CODE 标记 / SHA-256。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    拒绝时返回 {"ok": False, "error_code", "reason"}，绝不静默返回空结果。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    # 统一走 path_guard：越界防御 + 黑名单硬拦截（读场景不额外发明规则）
    dec = path_guard.check_read_path(root, rel_path, profile)
    if not dec.allowed:
        return _err(dec.error_code, dec.reason,
                    rel_path=rel_path, matched_entry=dec.matched_entry)

    abs_p = Path(dec.abs_path)
    if not abs_p.exists():
        return _err(path_guard.ERROR_FILE_NOT_FOUND,
                    f"文件不存在: {dec.rel_path}", rel_path=dec.rel_path)
    if not abs_p.is_file():
        return _err(path_guard.ERROR_NOT_A_FILE,
                    f"该路径是目录不是文件: {dec.rel_path}", rel_path=dec.rel_path)

    try:
        seg = read_source_segment(abs_p, start_line, end_line)
    except ValueError as e:
        return _err("BAD_LINE_RANGE", str(e), rel_path=dec.rel_path)

    return {
        "ok": True,
        "rel_path": dec.rel_path,
        "abs_path": str(abs_p),
        "write_mode": dec.write_mode,
        **seg,
    }


# --------------------------------------------------------------------------
# 工具 5：get_symbol
# --------------------------------------------------------------------------

def _iter_source_files_under(root: Path, rel_dir: str):
    """枚举单个目录（相对工程根）下的源码文件 rel_path（正斜杠）。

    与 _collect_untracked_files 同一套剪枝约定：黑名单子目录不进入、
    文件名含 ".bak" 的备份文件剔除、只收 _SOURCE_SUFFIXES 后缀。
    """
    base = root / rel_dir.replace("/", os.sep)
    if not base.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        # 剪枝：黑名单目录不进入（与 _collect_untracked_files 一致）
        dirnames[:] = [
            x for x in dirnames
            if not any(path_guard.match_dir_entry(
                os.path.relpath(os.path.join(dirpath, x), str(root)).replace("\\", "/"),
                e)
                for e in path_guard.SYSTEM_READONLY_BLACKLIST)
        ]
        for fn in filenames:
            lower = fn.lower()
            if not lower.endswith(_SOURCE_SUFFIXES) or _BAK_SUBSTRING in lower:
                continue
            yield os.path.relpath(str(Path(dirpath) / fn), str(root)).replace("\\", "/")


def _build_default_scope_files(root: Path, profile, active) -> tuple[list[str], dict]:
    """构建默认搜索范围（规范 4.2：active_build_and_writable_dirs）。

    = 生效 Target 编译清单内、工程根内的源文件
      ∪ writable_dirs / guarded_user_code_dirs 下实际存在的源文件
      （覆盖用户已新建但尚未加入 .uvprojx 的文件）。

    编译清单条目同样逐个过 path_guard.check_read_path：命中黑名单
    （Drivers / CMSIS / MDK-ARM 等）或只读后缀的一律剔除——"绝不默认扫
    Drivers/CMSIS 全库"由黑名单硬拦截保证，而非依赖目录遍历剪枝。
    被剔除条目属预期内规则拦截，不进 skipped_files，只计入统计。
    """
    compile_candidates: set[str] = set()
    for g in active.groups:
        for sf in g["files"]:
            rel = sf.rel_path
            if rel.startswith("../"):
                continue  # 工程外条目不参与搜索
            lower = rel.lower()
            if not lower.endswith(_SOURCE_SUFFIXES) or _BAK_SUBSTRING in lower:
                continue
            compile_candidates.add(rel)

    scan_dirs = sorted({*profile.writable_dirs, *profile.guarded_user_code_dirs})
    walk_candidates: set[str] = set()
    for d in scan_dirs:
        walk_candidates.update(_iter_source_files_under(root, d))

    merged = sorted({*compile_candidates, *walk_candidates}, key=str.lower)
    allowed: list[str] = []
    blocked = 0
    for rel in merged:
        dec = path_guard.check_read_path(str(root), rel, profile)
        if dec.allowed:
            allowed.append(dec.rel_path)
        else:
            blocked += 1  # 黑名单 / 备份等预期内拦截，静默剔除
    breakdown = {
        "compile_list_candidates": len(compile_candidates),
        "whitelist_dir_candidates": len(walk_candidates),
        "merged_unique": len(merged),
        "blocked_by_path_guard": blocked,
    }
    return allowed, breakdown


def _build_custom_scope_files(root: Path, profile, scope_entries: list[str]):
    """显式 scope 覆盖：相对路径列表（目录或文件），全部按源码后缀过滤。

    返回 (files, skipped, issues, normalized_entries)。
    路径穿越类拒绝（".." / 绝对路径）由 normalize_rel_path 抛 PathRejected
    上传给主函数整体拒绝；不存在的条目记入 issues 不中断；被 path_guard
    拒绝的条目（黑名单 / 只读后缀 / 备份）逐条记入 skipped_files 透明上报。
    """
    allowed: list[str] = []
    skipped: list[dict] = []
    issues: list[str] = []
    normalized: list[str] = []
    seen: set[str] = set()

    def _add_candidate(rel: str):
        key = rel.lower()
        if key in seen:
            return
        seen.add(key)
        if not rel.lower().endswith(_SOURCE_SUFFIXES):
            skipped.append({
                "rel_path": rel,
                "error_code": "NOT_A_SOURCE_FILE",
                "reason": "不在源码后缀清单内，仅搜索 " + ", ".join(_SOURCE_SUFFIXES),
            })
            return
        dec = path_guard.check_read_path(str(root), rel, profile)
        if dec.allowed:
            allowed.append(dec.rel_path)
        else:
            skipped.append({"rel_path": rel, "error_code": dec.error_code,
                            "reason": dec.reason})

    for raw in scope_entries:
        rel_norm = path_guard.normalize_rel_path(raw)
        normalized.append(rel_norm)
        abs_e = root / rel_norm.replace("/", os.sep)
        if abs_e.is_dir():
            for f in sorted(_iter_source_files_under(root, rel_norm)):
                _add_candidate(f)
        elif abs_e.is_file():
            _add_candidate(rel_norm)
        else:
            issues.append(f"scope 条目不存在: {rel_norm}")
    return allowed, skipped, issues, normalized


def _clean_line_for_classify(stripped: str) -> str:
    """分类前的轻量清理：剥前置块注释、行尾 // 注释与行尾 /*...*/ 注释。

    仅服务于"行尾分号判定"与"前缀类型样判定"，属启发式（字符串字面量
    中的 "//" 等极端情形可能误剥），不影响符号匹配本身。
    """
    s = stripped
    if s.startswith("/*"):
        end = s.find("*/")
        if end != -1:
            s = s[end + 2:]
    s = s.strip()
    cp = s.find("//")
    if cp != -1:
        s = s[:cp]
    s = s.strip()
    if s.endswith("*/"):
        bp = s.rfind("/*")
        if bp != -1:
            s = s[:bp].strip()
    return s


def _classify_definition(line: str, symbol_name: str, next_nonempty: str | None) -> bool:
    """启发式判定该行是否为符号"定义"（True），其余归"引用"（False）。

    正则启发式、非完整 C 语法分析，按优先级（命中第一条即归类）：
      a. 函数定义：<类型样前缀> symbol(...)，行尾无 ";"，且函数体在本行
         或紧随的第一个非空行以 "{" 开启（区分函数体与声明 / 调用）；
      b. 宏定义：行以 "#define symbol" 开头（兼容 "# define"）；
      c. 变量 / 结构体 / typedef 定义：行以 ";" 结尾、symbol 后不紧跟 "("
         （紧跟时按"调用 / 原型"优先归引用）、且 symbol 前是"类型样前缀"
         （非纯空白且不含 "="）——裸赋值语句与 "=" 右侧的表达式引用归引用。

    已知局限（文本层面歧义，启发式不追求 100% 准确）：
    带前置块注释的函数定义行、K&R 老式函数定义、一行内"定义 + 引用"混合
    （如 "int x = MACRO_NAME;" 对 MACRO_NAME）等复杂场景可能误判。
    """
    stripped = line.strip()
    eff = _clean_line_for_classify(stripped)
    first = re.search(rf"\b{re.escape(symbol_name)}\b", eff)
    if first is None:
        return False  # 符号仅出现在被剥离的注释里，无语义，归引用
    prefix = eff[:first.start()]
    ends_with_semi = eff.endswith(";")
    call_after = re.search(rf"\b{re.escape(symbol_name)}\s*\(", eff) is not None

    # a. 函数定义
    if call_after and re.fullmatch(r"[\w\s\*]*", prefix) and not ends_with_semi:
        if "{" in eff[first.end():]:
            return True
        if next_nonempty is not None:
            nxt = next_nonempty.strip()
            if nxt.startswith("{") or nxt.endswith("{"):
                return True
        return False

    # b. 宏定义
    if re.match(rf"#\s*define\s+{re.escape(symbol_name)}\b", eff):
        return True

    # c. 变量 / 结构体 / typedef 定义
    type_like_prefix = bool(prefix.strip()) and "=" not in prefix
    if ends_with_semi and not call_after and type_like_prefix:
        return True
    return False


def _scan_file_lines(rel_path: str, lines: list[str], symbol_name: str,
                     sym_re, definitions: list, references: list) -> None:
    """单文件逐行匹配符号（整词边界）并按启发式分类追加到两个列表。"""
    total = len(lines)
    for i, line in enumerate(lines):
        if not sym_re.search(line):
            continue
        # 紧随的第一个非空行（用于函数体 "{" 判定），行号仍按真实行号
        next_nonempty = None
        for j in range(i + 1, total):
            if lines[j].strip():
                next_nonempty = lines[j]
                break
        is_def = _classify_definition(line, symbol_name, next_nonempty)
        entry = {"rel_path": rel_path, "line": i + 1, "context": line.rstrip()}
        (definitions if is_def else references).append(entry)


def get_symbol(
    project_root: str,
    symbol_name: str,
    scope: str | list[str] | None = None,
    profile_path: str | None = None,
) -> dict:
    """在默认范围（编译清单 ∪ 白名单目录）内搜索符号的定义与引用位置。

    默认 scope（规范 4.2 active_build_and_writable_dirs）：生效 Target 编译
    清单内源文件 ∪ writable_dirs/guarded_user_code_dirs 下实际存在的源文件；
    黑名单（Drivers/CMSIS/MDK-ARM 等）一律硬拦截，绝不递归扫描全库。
    scope 也可显式传相对路径列表（目录或文件）覆盖默认范围，用于调试或
    明确缩小范围；列表条目仍受 path_guard 校验（黑名单条目记入 skipped）。

    定义 / 引用判定为正则启发式（整词边界 + 规则 a/b/c），非完整 C 语法
    分析：复杂场景（前置注释的定义行、K&R 定义、行内混合等）可能误判，
    关键结论建议用 read_source 复核。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    拒绝时返回 {"ok": False, "error_code", "reason"}，绝不静默返回空结果。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    sym = symbol_name.strip() if isinstance(symbol_name, str) else symbol_name
    if not isinstance(sym, str) or not _C_IDENTIFIER_RE.fullmatch(sym):
        return _err(
            "INVALID_SYMBOL_NAME",
            f"symbol_name 必须是合法 C 标识符（字母/下划线开头，仅含字母数字"
            f"下划线），收到 {symbol_name!r}",
        )
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    skipped: list[dict] = []
    scope_issues: list[str] = []
    scope_entries: list[str] = []
    breakdown: dict = {}

    if scope is None or (isinstance(scope, str) and scope.strip() == _SCOPE_DEFAULT):
        # 默认范围依赖编译清单 → 需解析 .uvprojx 生效 Target
        adapter = KeilAdapter(root, profile.uvprojx_path)
        try:
            active, _all_targets, names = _resolve_active_target(adapter, profile)
        except Exception as e:
            return _err("UVPROJX_PARSE_FAILED",
                        f".uvprojx 解析失败（{profile.uvprojx_path}）: {e}")
        if active is None:
            return _err(
                "ACTIVE_TARGET_NOT_FOUND",
                f"配置的 active_target {profile.active_target!r} 不在 .uvprojx 中；"
                f"可用 Target: {names}",
            )
        files, breakdown = _build_default_scope_files(root, profile, active)
        scope_mode = _SCOPE_DEFAULT
    elif isinstance(scope, list):
        scope_mode = "custom"
        for item in scope:
            if not isinstance(item, str) or not item.strip():
                return _err("INVALID_SCOPE",
                            f"scope 列表条目必须是非空字符串，收到 {item!r}")
        try:
            files, skipped, scope_issues, scope_entries = \
                _build_custom_scope_files(root, profile, scope)
        except path_guard.PathRejected as e:
            return _err(e.error_code, f"scope 条目非法: {e.reason}",
                        matched_entry=e.matched_entry)
    else:
        return _err(
            "INVALID_SCOPE",
            "scope 必须为 None、'active_build_and_writable_dirs'（默认）或"
            f"相对路径列表（目录/文件），收到 {scope!r}",
        )

    sym_re = re.compile(rf"\b{re.escape(sym)}\b")
    definitions: list[dict] = []
    references: list[dict] = []
    read_failures: list[dict] = []
    for rel in files:
        abs_p = root / rel.replace("/", os.sep)
        try:
            raw = abs_p.read_bytes()
        except OSError as e:
            read_failures.append({"rel_path": rel, "error_code": "FILE_READ_FAILED",
                                  "reason": str(e)})
            continue
        enc = detect_encoding(raw)
        if enc == "binary":
            read_failures.append({"rel_path": rel, "error_code": "BINARY_FILE_SKIPPED",
                                  "reason": "探测为二进制文件，不参与符号搜索"})
            continue
        text = decode_with(raw, enc)
        _scan_file_lines(rel, split_source_lines(text), sym, sym_re,
                         definitions, references)

    skipped = skipped + read_failures

    # 确定性排序 + 输出上限截断
    definitions.sort(key=lambda d: (d["rel_path"].lower(), d["line"]))
    references.sort(key=lambda d: (d["rel_path"].lower(), d["line"]))

    out: dict = {
        "ok": True,
        "project_root": str(root),
        "symbol_name": sym,
        "scope_mode": scope_mode,
        "scope_entries": scope_entries,
        "files_searched": len(files),
        "definitions": definitions[:_MAX_HITS_PER_LIST],
        "references": references[:_MAX_HITS_PER_LIST],
        "skipped_files": skipped[:_SKIPPED_LIMIT],
        "note": "定义/引用按正则启发式判定（整词边界 + 类型前缀/分号/花括号规则），"
                "非完整 C 语法分析，复杂场景可能误判；关键结论可用 read_source 复核",
    }
    if breakdown:
        out["scope_breakdown"] = breakdown
    if scope_issues:
        out["scope_issues"] = scope_issues
    if len(definitions) > _MAX_HITS_PER_LIST:
        out["definitions_truncated"] = True
    if len(references) > _MAX_HITS_PER_LIST:
        out["references_truncated"] = True
    if len(skipped) > _SKIPPED_LIMIT:
        out["skipped_truncated"] = True
    return out


LIST_STRUCTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "include_headers": {
            "type": "boolean", "default": True,
            "description": "是否包含清单内 FileType=5 的文本/头文件条目",
        },
        "group_filter": {
            "type": "string",
            "description": "可选：按 Group 名做大小写不敏感的子串过滤",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root"],
}

LIST_STRUCTURE_DESCRIPTION = (
    "列出 Keil 生效 Target 的源文件分组、Include Paths、全局宏、"
    "白名单内新建文件提示，以及每个文件的写入权限分级"
    "（FULL_WRITE / USER_CODE_ONLY / READ_ONLY）。"
    "源文件仅来自 .uvprojx 编译清单，绝不递归扫描目录发现源码。"
)

READ_SOURCE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "rel_path": {"type": "string", "description": "相对工程根的文件路径（正/反斜杠均可）"},
        "start_line": {"type": "integer", "minimum": 1, "default": 1},
        "end_line": {"type": "integer", "minimum": 1,
                     "description": "可选：默认读到文件末尾"},
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root", "rel_path"],
}

READ_SOURCE_DESCRIPTION = (
    "按真实行号（1 起始）读取工程内源码片段，返回编码（UTF-8/GBK 等）、"
    "换行符（CRLF/LF/MIXED）、是否含 /* USER CODE BEGIN 标记与文件 SHA-256。"
    "路径经 path_guard 统一校验：含 '..'、绝对路径、越界、命中黑名单一律拒绝并说明原因。"
)

GET_SYMBOL_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "symbol_name": {
            "type": "string",
            "description": "待搜索的 C 标识符（函数/宏/全局变量/类型名），"
                           "仅接受合法标识符，整词边界匹配",
        },
        "scope": {
            "description": "可选：默认 'active_build_and_writable_dirs'——生效 Target "
                           "编译清单内源文件 ∪ writable/guarded 目录下实际存在的源文件"
                           "（黑名单 Drivers/CMSIS/MDK-ARM 一律硬拦截，绝不递归扫全库）；"
                           "也可传相对路径列表（目录或文件）显式覆盖默认范围",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root", "symbol_name"],
}

GET_SYMBOL_DESCRIPTION = (
    "按整词边界搜索符号，返回定义位置列表与引用位置列表（每条含 rel_path、"
    "真实行号 line 与单行上下文 context）。默认只搜编译清单 ∪ 白名单目录内"
    "的源文件，绝不递归扫描 Drivers/CMSIS 全库。定义/引用判定为正则启发式"
    "（函数定义/宏定义/变量定义三条规则），非完整 C 语法分析，复杂场景可能误判。"
)

# json 导出便利（供 MCP 壳与测试做"无 .bak"全量断言）
def to_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2, default=str)
