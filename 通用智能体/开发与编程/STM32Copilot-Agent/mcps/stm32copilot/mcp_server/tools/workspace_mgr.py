# -*- coding: utf-8 -*-
"""工具 1：init_project_profile —— 工程画像初稿生成（纯只读，不落盘）。

输入：project_root（工程根路径）、svd_search_roots（可选，本地 Keil Packs 目录列表）。
输出：检测到的 .uvprojx、Target 列表、芯片型号、库类型、.ioc 是否存在、
推荐白名单目录、SVD 路径、配置初稿 YAML 预览。

红线：本工具只生成初稿（preview），绝不自动写盘覆盖已存在的
.stm32_copilot.yaml；落盘由用户确认后的后续流程执行。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..adapters.keil_stm32 import KeilAdapter, detect_library_type, walk_files
from ..core import path_guard
from ..core.profile_store import (
    PROFILE_FILENAME,
    ProfileError,
    build_draft_profile,
    default_profile_path,
    draft_to_yaml,
    update_writable_dirs,
    validate_profile,
)
from .project_read import _load_profile_or_error


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _find_ioc(project_root: Path) -> list[Path]:
    return walk_files(project_root, ".ioc", max_files=50)


_VER_DIR_RE = re.compile(r"^\d+(?:\.\d+)*$")


def _extract_svd_version(f: Path, root: Path) -> tuple[int, ...] | None:
    """提取 SVD 路径相对搜索根的第一个版本号目录段（如 "4.1.3" → (4, 1, 3)）。

    Keil DFP 布局形如 <根>/<器件包>/<版本>/CMSIS/SVD/xxx.svd；不含版本号
    目录段的路径返回 None（排序时排在有版本号的之后），不报错。
    """
    try:
        parts = f.relative_to(root).parts
    except ValueError:
        parts = f.parts
    for seg in parts[:-1]:  # 末段是文件名，不参与版本识别
        if _VER_DIR_RE.match(seg):
            return tuple(int(x) for x in seg.split("."))
    return None


def _sort_svd_candidates(cands: list[Path], root: Path) -> list[Path]:
    """SVD 候选统一排序：有版本号目录段的按版本新→旧在前，无版本号的按字典序在后。

    exact / starts 两个匹配分支共用本函数，排序逻辑只此一份；同版本并列
    或无版本号时回退原字典序，与旧排序行为保持一致。
    """
    plain: list[Path] = []
    versioned: list[tuple[tuple[int, ...], Path]] = []
    for f in sorted(cands):  # 先按原字典序，稳定排序保证同版本并列时顺序不变
        ver = _extract_svd_version(f, root)
        if ver is None:
            plain.append(f)
        else:
            versioned.append((ver, f))
    if versioned:
        width = max(len(v) for v, _ in versioned)
        # 逐段取负并补齐到等长：升序排序即"版本号新的在前"（4.1.3 先于 3.1.1）
        versioned.sort(key=lambda vf: tuple(-c for c in vf[0]) + (0,) * (width - len(vf[0])))
    return [f for _, f in versioned] + plain


def _search_svd(roots: list[str], device: str) -> tuple[str | None, list[str]]:
    """在 svd_search_roots 中搜索芯片对应的 SVD 文件。

    匹配策略：按设备名逐级缩短前缀（STM32H743VITx → STM32H743 → …），
    精确 <前缀>.svd 优先；同一前缀命中多个文件时优先取版本号目录段较新
    的（Keil DFP 多版本并存时取新版，而非路径字典序的旧版），无版本号
    段按字典序兜底。未找到返回 (None, 尝试记录)。
    """
    tried: list[str] = []
    prefixes = [device]
    p = device
    while len(p) > 6:
        p = p[:-1]
        prefixes.append(p)

    for root in roots:
        r = Path(root)
        if not r.is_dir():
            tried.append(f"跳过不存在的搜索目录: {root}")
            continue
        svds: list[Path] = walk_files(r, ".svd", max_files=20000)
        svds_l = [(f, f.name.lower()) for f in svds]
        for prefix in prefixes:
            pl = prefix.lower()
            exact = _sort_svd_candidates([f for f, n in svds_l if n == f"{pl}.svd"], r)
            starts = _sort_svd_candidates([f for f, n in svds_l if n.startswith(pl)], r)
            if exact:
                return str(exact[0]), tried
            if starts:
                return str(starts[0]), tried
            tried.append(f"{root} 中未找到 {prefix}*.svd")
    return None, tried


def _recommend_dirs(targets, readonly_blacklist) -> tuple[list[str], list[str], list[str]]:
    """由编译清单文件的父目录推导推荐目录（顶层折叠）。

    返回 (顶层目录全集, writable 推荐, guarded 推荐)。
    - 剔除命中黑名单（含系统硬编码）与越出工程根的路径；
    - CubeMX 生成目录 Core：当工程含 .ioc 时推荐归 guarded_user_code_dirs。
    """
    from ..core.path_guard import match_dir_entry  # 局部导入避免环

    top_dirs: set[str] = set()
    for t in targets:
        for _, sf in t.iter_files():
            if sf.rel_path.startswith("../"):
                continue  # 越出工程根的条目不参与推荐
            parent = os.path.dirname(sf.rel_path)
            if not parent:
                continue
            top_dirs.add(parent.split("/", 1)[0])
    top_dirs.discard("")

    ordered = sorted(top_dirs)
    writable: list[str] = []
    guarded: list[str] = []
    for d in ordered:
        if any(match_dir_entry(d, e) for e in readonly_blacklist):
            continue
        writable.append(d)
    return ordered, writable, guarded


def init_project_profile(
    project_root: str,
    svd_search_roots: list[str] | None = None,
    profile_path: str | None = None,
) -> dict:
    """生成工程画像配置初稿（仅返回 preview，不写盘）。

    profile_path：可选，检查 existing_profile 时的配置位置（默认工程根下）。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在或不是目录: {project_root!r}")
    root = root.resolve()

    # 1. 定位 .uvprojx（只找配置文件，与源码列举无关）
    info = KeilAdapter.detect(str(root))
    if not info.supported:
        return _err("UVPROJX_NOT_FOUND",
                    f"工程根下未找到 .uvprojx（已跳过构建产物目录），无法生成 Keil 画像: {root}")

    uvprojx_rel = info.candidates[0]
    warnings: list[str] = []
    if len(info.candidates) > 1:
        warnings.append(
            f"发现多个 .uvprojx，已选择 {uvprojx_rel}；全部候选: {info.candidates}。"
            "确认前请人工核对是否为目标工程"
        )

    # 2. 解析 Targets（真实 XML 结构，非猜测）
    adapter = KeilAdapter(root, uvprojx_rel)
    try:
        targets = adapter.parse_build_targets()
    except Exception as e:  # XML 解析失败等
        return _err("UVPROJX_PARSE_FAILED", f".uvprojx 解析失败（{uvprojx_rel}）: {e}")
    if not targets:
        return _err("UVPROJX_NO_TARGETS", f".uvprojx 中没有任何 <Target>: {uvprojx_rel}")
    target_names = [t.name for t in targets]
    active_target = target_names[0]
    primary = targets[0]
    warnings.extend(primary.warnings)

    # 3. 库类型识别（目录证据 + 编译宏证据）
    library_type = detect_library_type(root, primary.defines)

    # 4. .ioc 探测
    iocs = _find_ioc(root)
    ioc_rel = None
    if iocs:
        try:
            ioc_rel = os.path.relpath(str(iocs[0]), str(root)).replace("\\", "/")
        except ValueError:
            ioc_rel = str(iocs[0])
        if len(iocs) > 1:
            warnings.append(f"发现多个 .ioc，已取 {ioc_rel}；其余: {[str(x) for x in iocs[1:]]}")

    # 5. 推荐白名单目录（排除黑名单）
    system_blacklist = ("Drivers", "Middlewares", "RTE", "Objects", "Listings",
                        "DebugConfig", "MDK-ARM")
    _, writable_rec, _ = _recommend_dirs(targets, system_blacklist)
    guarded_rec: list[str] = []
    if ioc_rel and "Core" in writable_rec:
        # CubeMX 工程特征：.ioc 存在 → Core 目录属重新生成范围，推荐保护
        guarded_rec = ["Core"]
        writable_rec = [d for d in writable_rec if d != "Core"]

    # 6. SVD 搜索（可选）
    svd_path = None
    svd_notes: list[str] = []
    if svd_search_roots and primary.device:
        svd_path, svd_notes = _search_svd(svd_search_roots, primary.device)
        if svd_path is None:
            warnings.append("SVD 未找到，尝试图径见 svd_search_notes；可后续手动补充 svd_path")
    elif not svd_search_roots:
        warnings.append("未提供 svd_search_roots，跳过 SVD 搜索（query_svd 工具需要它）")

    # 7. 构建初稿（仅内存）+ 自检
    draft = build_draft_profile(
        project_root=str(root),
        uvprojx_rel_path=uvprojx_rel,
        targets=target_names,
        active_target=active_target,
        chip_model=primary.device or None,
        library_type=library_type,
        ioc_rel_path=ioc_rel,
        svd_path=svd_path,
        recommended_writable_dirs=writable_rec,
        recommended_guarded_dirs=guarded_rec,
    )
    draft_errs = validate_profile(draft, str(root))
    if draft_errs:
        warnings.append("初稿自检未通过: " + "; ".join(draft_errs))

    existing = (Path(profile_path) if profile_path else default_profile_path(root)).is_file()
    if existing:
        warnings.append(
            f"{PROFILE_FILENAME} 已存在：本工具不会覆盖；初稿仅供对照，"
            "确认更新需走显式落盘流程"
        )

    return {
        "ok": True,
        "project_root": str(root),
        "uvprojx_path": uvprojx_rel,
        "uvprojx_candidates": info.candidates,
        "targets": target_names,
        "active_target_suggestion": active_target,
        "detected_device": primary.device,
        "vendor": primary.vendor,
        "library_type": library_type,
        "ioc_path": ioc_rel,
        "ioc_exists": bool(ioc_rel),
        "svd_path": svd_path,
        "svd_search_notes": svd_notes,
        "recommended_writable_dirs": writable_rec,
        "recommended_guarded_dirs": guarded_rec,
        "include_paths": primary.include_paths,
        "defines": primary.defines,
        "existing_profile": existing,
        "write_to_disk": False,           # 明示：本工具不落盘
        "config_preview_yaml": draft_to_yaml(draft),
        "warnings": warnings,
    }


# ---- manage_workspace_dirs 错误码 ----
ERROR_INVALID_ACTION = "INVALID_ACTION"                    # action 非法或缺参
ERROR_ALREADY_EXISTS = "ALREADY_EXISTS"                    # create_confirmed 目标已存在
ERROR_DIR_NOT_FOUND = "DIR_NOT_FOUND"                      # add_existing 目标目录不存在
ERROR_ALREADY_IN_GUARDED = "ALREADY_IN_GUARDED"            # 已登记受保护区，不可入白名单
ERROR_MKDIR_FAILED = "MKDIR_FAILED"                        # 创建目录失败
ERROR_NOT_REGISTERED = "NOT_REGISTERED"                    # remove 时条目未登记
ERROR_PROTECTED_DIR_REMOVAL_NOT_SUPPORTED = "PROTECTED_DIR_REMOVAL_NOT_SUPPORTED"


def _guard_dir_action(root: Path, profile, rel_dir_path: str, *, check_mutex: bool):
    """对 propose_create / create_confirmed / add_existing 的目录做路径守卫。

    复用 path_guard.check_read_path 完成越界防御与黑名单硬拦截。该校验对
    "尚不存在的路径"同样生效：normalize_rel_path 与 resolve_inside_root 不依赖
    路径存在性，黑名单匹配是纯字符串逐段判定，不会因目录不存在而跳过校验。

    check_mutex=True 时额外做互斥校验：已在 guarded_user_code_dirs 的目录不可
    再登记进 writable_dirs（一个目录不能同时是白名单可写与受保护区，避免权限
    判定歧义）。propose_create 只需给出"存在/不存在"的探测结论，不承担登记
    语义，故传 False——对已存在的受保护目录应返回"已存在"提示而非互斥拒绝。

    返回 (rel_norm, err)：err 非 None 表示拒绝（已含错误码与原因）。
    """
    dec = path_guard.check_read_path(root, rel_dir_path, profile)
    if not dec.allowed:
        return None, _err(dec.error_code, dec.reason,
                          rel_dir_path=rel_dir_path,
                          matched_entry=dec.matched_entry)
    rel_norm = dec.rel_path
    if not check_mutex:
        return rel_norm, None
    guarded_hit = next(
        (d for d in (profile.guarded_user_code_dirs or [])
         if path_guard.match_dir_entry(rel_norm, d)), None)
    if guarded_hit is not None:
        return None, _err(
            ERROR_ALREADY_IN_GUARDED,
            f"目录 {rel_norm!r} 已登记在受保护区 guarded_user_code_dirs（命中条目 "
            f"{guarded_hit!r}），不可再加入可写白名单 writable_dirs，否则写权限"
            "判定会产生歧义；如需调整请先从受保护区移除该条目",
            rel_dir_path=rel_norm, matched_entry=guarded_hit)
    return rel_norm, None


def _register_writable_dir(root: Path, rel_norm: str, profile_file):
    """把已通过守卫的目录登记进 writable_dirs（create_confirmed / add_existing 共用）。

    复用 profile_store.update_writable_dirs 的"读取-改字段-写回"，追加去重。
    返回 (updated_profile, err)：err 非 None 表示登记失败（已含错误码与原因）。
    """
    try:
        updated = update_writable_dirs(root, add=[rel_norm], profile_file=profile_file)
        return updated, None
    except ProfileError as e:
        return None, _err(e.code, e.message, rel_dir_path=rel_norm)


def _keil_include_hint(rel_norm: str) -> str:
    """向 Keil 添加 Include Path 的提示文本。"""
    return (f"请在 Keil 中：Project → Options for Target → C/C++ → "
            f"Include Paths，添加 .\\{rel_norm} 路径")


def manage_workspace_dirs(
    project_root: str,
    action: str,
    rel_dir_path: str | None = None,
    purpose_note: str | None = None,
    profile_path: str | None = None,
) -> dict:
    """管理工程可写白名单目录（规范 4.1 工具 2）。

    输入：
      action          list | propose_create | create_confirmed | add_existing | remove
      rel_dir_path    相对工程根的目录路径（action=list 时可省略）
      purpose_note    可选，人类可读用途说明，仅记录，不参与逻辑判断
      profile_path    可选，.stm32_copilot.yaml 显式位置；默认工程根下

    行为与安全边界：
    - list / propose_create 为纯只读，不创建、不写任何文件，可在真实工程上安全调用；
    - create_confirmed / add_existing / remove 会写盘（创建目录 / 写回 yaml），
      属写盘工具，禁止对真实工程执行，测试一律在合成临时工程上进行；
    - create_confirmed：先经 path_guard 校验（越界 → 黑名单），再做互斥校验
      （已在 guarded_user_code_dirs 的目录不得重复登记），校验全部通过后才
      mkdir（父目录一并创建），最后把条目追加进 writable_dirs（去重）。
      目标目录已存在报 ALREADY_EXISTS，不静默成功（改用 add_existing）；
    - add_existing：只登记已物理存在、尚未进白名单的目录，不创建目录；
      目录不存在则提示改用 create_confirmed；
    - remove：仅从 writable_dirs 移除登记，不删除磁盘目录与文件（纯取消信任，
      非删除操作）；受保护区 guarded_user_code_dirs 的条目当前版本不支持移除
      （需更谨慎流程）；未登记条目返回 NOT_REGISTERED 提示（不报错中止）。

    返回：始终附带当前 writable_dirs；create_confirmed / add_existing 附带
    Keil Include Path 提示文本。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在或不是目录: {project_root!r}")
    root = root.resolve()

    if action not in ("list", "propose_create", "create_confirmed",
                      "add_existing", "remove"):
        return _err(
            ERROR_INVALID_ACTION,
            "action 必须是 list / propose_create / create_confirmed / "
            f"add_existing / remove 之一，收到 {action!r}")

    if action != "list" and (not isinstance(rel_dir_path, str) or not rel_dir_path.strip()):
        return _err(ERROR_INVALID_ACTION,
                    f"action={action!r} 需要提供非空的 rel_dir_path")

    profile, perr = _load_profile_or_error(str(root), profile_path)
    if perr:
        return perr

    # ---------------- list：纯读 ----------------
    if action == "list":
        return {
            "ok": True,
            "action": "list",
            "project_root": str(root),
            "writable_dirs": list(profile.writable_dirs),
            "guarded_user_code_dirs": list(profile.guarded_user_code_dirs),
            "note": ("writable_dirs=可写白名单（FULL_WRITE/USER_CODE_ONLY）；"
                     "guarded_user_code_dirs=受保护生成目录（强制 USER_CODE_ONLY），"
                     "两者分开列出，勿混用"),
        }

    # ---------------- propose_create：纯读 + 校验，不创建 ----------------
    if action == "propose_create":
        rel_norm, gerr = _guard_dir_action(root, profile, rel_dir_path,
                                           check_mutex=False)
        if gerr:
            return gerr
        exists = (root / rel_norm.replace("/", os.sep)).exists()
        if exists:
            return {
                "ok": True,
                "action": "propose_create",
                "rel_dir_path": rel_norm,
                "status": "exists",
                "reason": "该目录已存在，如需登记进白名单请用 add_existing",
                "writable_dirs": list(profile.writable_dirs),
                "purpose_note": purpose_note,
            }
        return {
            "ok": True,
            "action": "propose_create",
            "rel_dir_path": rel_norm,
            "status": "proposed",
            "reason": "该目录尚不存在，若确认创建请改用 action=create_confirmed",
            "writable_dirs": list(profile.writable_dirs),
            "purpose_note": purpose_note,
        }

    # ---------------- create_confirmed：真实创建 + 登记（写盘） ----------------
    if action == "create_confirmed":
        rel_norm, gerr = _guard_dir_action(root, profile, rel_dir_path,
                                           check_mutex=True)
        if gerr:
            # 校验在 mkdir 之前完成：拒绝时磁盘不出现任何新目录
            return gerr
        abs_p = root / rel_norm.replace("/", os.sep)
        if abs_p.exists():
            return _err(
                ERROR_ALREADY_EXISTS,
                f"目标目录已存在: {rel_norm}；拒绝静默覆盖。"
                "如该目录尚未登记进白名单请改用 add_existing，已登记则无需重复操作",
                rel_dir_path=rel_norm)
        try:
            abs_p.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            return _err(ERROR_ALREADY_EXISTS,
                        f"目标目录在创建过程中已存在（并发）: {rel_norm}",
                        rel_dir_path=rel_norm)
        except OSError as e:
            return _err(ERROR_MKDIR_FAILED,
                        f"创建目录失败: {rel_norm} -> {e}", rel_dir_path=rel_norm)

        updated, rerr = _register_writable_dir(root, rel_norm, profile_path)
        if rerr:
            # 登记失败：回滚刚创建的空目录，避免留下"有目录无登记"的孤儿
            try:
                if abs_p.is_dir() and not any(abs_p.iterdir()):
                    abs_p.rmdir()
            except OSError:
                pass
            rerr["note"] = ("目录已创建但登记失败，已尝试清理刚创建的空目录；"
                            "请检查配置后重试")
            return rerr

        return {
            "ok": True,
            "action": "create_confirmed",
            "rel_dir_path": rel_norm,
            "created": True,
            "abs_path": str(abs_p),
            "purpose_note": purpose_note,
            "writable_dirs": list(updated.writable_dirs),
            "keil_include_path_hint": _keil_include_hint(rel_norm),
            "note": ("目录已创建并登记进 writable_dirs；新建目录的源文件仍需在 "
                     "Keil 中手动挂接进分组"),
        }

    # ---------------- add_existing：登记已存在目录（写 yaml，不创建） ----------------
    if action == "add_existing":
        rel_norm, gerr = _guard_dir_action(root, profile, rel_dir_path,
                                           check_mutex=True)
        if gerr:
            return gerr
        abs_p = root / rel_norm.replace("/", os.sep)
        if not abs_p.is_dir():
            return _err(
                ERROR_DIR_NOT_FOUND,
                f"目标目录不存在于磁盘: {rel_norm}；若需新建请改用 create_confirmed",
                rel_dir_path=rel_norm)
        if any(path_guard.match_dir_entry(rel_norm, d)
               for d in profile.writable_dirs or []):
            return {
                "ok": True,
                "action": "add_existing",
                "rel_dir_path": rel_norm,
                "added": False,
                "status": "already_registered",
                "reason": "该目录已在 writable_dirs 中，无需重复登记",
                "writable_dirs": list(profile.writable_dirs),
                "purpose_note": purpose_note,
            }
        updated, rerr = _register_writable_dir(root, rel_norm, profile_path)
        if rerr:
            return rerr
        return {
            "ok": True,
            "action": "add_existing",
            "rel_dir_path": rel_norm,
            "added": True,
            "status": "registered",
            "purpose_note": purpose_note,
            "writable_dirs": list(updated.writable_dirs),
            "keil_include_path_hint": _keil_include_hint(rel_norm),
            "note": "已存在目录已登记进 writable_dirs（未创建、未改动目录内容）",
        }

    # ---------------- remove：仅移除登记，不删目录与文件 ----------------
    try:
        rel_norm = path_guard.normalize_rel_path(rel_dir_path)
    except path_guard.PathRejected as e:
        return _err(e.error_code, e.reason, rel_dir_path=rel_dir_path)

    guarded_hit = next(
        (d for d in profile.guarded_user_code_dirs or []
         if path_guard.match_dir_entry(rel_norm, d)), None)
    if guarded_hit is not None:
        return _err(
            ERROR_PROTECTED_DIR_REMOVAL_NOT_SUPPORTED,
            f"目录 {rel_norm!r} 位于受保护区 guarded_user_code_dirs（命中条目 "
            f"{guarded_hit!r}），受保护目录的移除需要更谨慎的流程，当前版本不支持",
            rel_dir_path=rel_norm, matched_entry=guarded_hit)

    if not any(path_guard.match_dir_entry(rel_norm, d)
               for d in profile.writable_dirs or []):
        return {
            "ok": True,
            "action": "remove",
            "rel_dir_path": rel_norm,
            "removed": False,
            "not_registered": True,
            "error_code": ERROR_NOT_REGISTERED,
            "reason": (f"{rel_norm} 不在任何已登记列表（writable_dirs / "
                       f"guarded_user_code_dirs）中，没有可移除的记录（NOT_REGISTERED）"),
            "writable_dirs": list(profile.writable_dirs),
            "purpose_note": purpose_note,
        }

    try:
        updated = update_writable_dirs(root, remove=[rel_norm], profile_file=profile_path)
    except ProfileError as e:
        return _err(e.code, e.message, rel_dir_path=rel_norm)

    return {
        "ok": True,
        "action": "remove",
        "rel_dir_path": rel_norm,
        "removed": True,
        "purpose_note": purpose_note,
        "writable_dirs": list(updated.writable_dirs),
        "disk_cleanup": "未执行",
        "note": "仅从白名单移除登记，目录与其中文件未被删除（非删除操作）",
    }


TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "svd_search_roots": {
            "type": "array", "items": {"type": "string"},
            "description": "可选：本地 Keil Packs 目录列表，用于搜索芯片 SVD",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：检查 existing_profile 时的 .stm32_copilot.yaml 位置；默认为工程根下",
        },
    },
    "required": ["project_root"],
}

TOOL_DESCRIPTION = (
    "探测 Keil 工程并生成 .stm32_copilot.yaml 配置初稿预览"
    "（uvprojx 路径 / Target / 芯片 / 库类型 / .ioc / 推荐白名单）。"
    "纯只读，不落盘；初稿经用户确认后由后续显式流程写入。"
)

MANAGE_WORKSPACE_DIRS_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "action": {
            "type": "string",
            "enum": ["list", "propose_create", "create_confirmed",
                     "add_existing", "remove"],
            "description": "list=列出当前白名单；propose_create=仅校验不创建；"
                           "create_confirmed=创建并登记；add_existing=登记已存在目录；"
                           "remove=从白名单移除登记",
        },
        "rel_dir_path": {
            "type": "string",
            "description": "相对工程根的目录路径（action=list 时可省略）",
        },
        "purpose_note": {
            "type": "string",
            "description": "可选：人类可读的用途说明，仅记录，不参与逻辑判断",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下",
        },
    },
    "required": ["project_root", "action"],
}

MANAGE_WORKSPACE_DIRS_DESCRIPTION = (
    "管理工程可写白名单目录：list 只读列出 writable_dirs 与 "
    "guarded_user_code_dirs（分开标注）；propose_create 纯读校验（越界/黑名单拒绝，"
    "已存在则提示改用 add_existing）；create_confirmed 经 path_guard 与互斥校验后"
    "创建目录并登记进 .stm32_copilot.yaml（目标已存在报 ALREADY_EXISTS）；"
    "add_existing 登记已物理存在的目录；remove 仅从白名单移除登记、不删磁盘文件。"
    "list/propose_create 纯读，其余为写盘工具，须在合成工程上调用。"
)
