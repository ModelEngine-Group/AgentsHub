# -*- coding: utf-8 -*-
"""工具 15：plan_register_keil_source / apply_register_keil_source（M2 .uvprojx 注册器）。

把新源文件登记进 Keil 编译清单（.uvprojx）：追加 <File> 条目（组不存在则新建
分组）、可选把 include_dir 追加进 active_target 的 Cads/IncludePath。本工具
只做"登记进编译清单"，不做源文件内容修改——内容修改仍走 safe_editor 的
plan_source_edit / apply_source_edit（模块级红线）。

为什么独立成模块而不并入 safe_editor.py：
- 职责边界不同：safe_editor 三件套管"源文件内容编辑"（行区间替换、USER CODE
  块边界校验），本工具管"工程清单结构登记"（<File>/<Group>/IncludePath 节点
  变更）——两类操作的锚点体系、校验规则、错误码均不同；本工具绝不触碰源码
  内容，safe_editor 也绝不触碰 .uvprojx，分开便于各自测试与演进（新模块独立
  文件，不往已 900 行的共享文件里追加）。
- 机制复用不等于代码同文件：path_guard.check_uvprojx_write_path（写路径第 4
  级受控变体）、encoding_utils 编码探测、_load_profile_or_error 画像加载、
  safe_editor.register_snapshot（备份登记进同一张快照表，rollback_source_edit
  可直接回滚编译清单改动）全部复用既有实现，本模块不另起备份体系。

实测依据（tools/uvprojx_safety_test/uvprojx_rewrite_safety_test.py，自校验
16/16，2026-11-29 会话记录第六段）——以下实现要点全部照做：
1. 字节级锚点插入，而非 XML 整树重新序列化：XML 声明行、行尾、BOM 等格式
   细节对 Keil 敏感，整树序列化会破坏格式。实测字节级插入后 UV4 -b exit=0
   且新文件真实编译（.o 产出），"无损重载"成立。
2. 写入前强制"XML 声明编码与实际字节一致性"校验：声明 UTF-8 但字节为 GBK
   时 UV4 -b 直接挂死（120s 超时兜底，而非正常报错退出）。本工具在 plan 与
   apply 两处拒绝这种文件，绝不让不一致文件流向 run_keil_build——先校验
   才允许构建，这正是实测踩中的"挂死"根因防线。
3. FilePath / IncludePath 拒绝非 ASCII：含中文路径的源文件经 UV4 命令行构建
   时路径被系统 ANSI 页（GBK）转码，armclang 报 "no such file or directory"
   （exit=2）。必须在写入前拒绝（NON_ASCII_PATH），不能静默写入后留给用户
   在构建时才发现。组名不受此限（不进命令行，XML 层面安全），但要求原编码
   能表示（装不下即整体拒绝，不转码）。
4. apply 写入后立即做"移除即还原"字节级自检：读回 → 按锚点移除刚插入的字节
   块 → 与写入前字节逐字节比较，确保锚点定位可逆、没有副作用扩散到其他条
   目；自检失败立即从备份恢复原文件并报错（REVERT_CHECK_FAILED）。
5. 两步状态流（plan/apply）：与 plan_source_edit/apply_source_edit 的五步状态
   流保持一致的用户确认节奏，apply 必须显式 user_confirmed=true，禁止一轮内
   连续触发 plan 与 apply；同一 plan 只能成功 apply 一次。

计划表为进程内内存字典（模块级），MCP 服务进程重启即丢失：plan 丢失 →
apply 返回 PLAN_NOT_FOUND，需重新 plan（与 safe_editor 同款可接受设计）。
备份目录 .ai_backup/ 已在 path_guard 系统黑名单中，对全部工具不可读写。
"""

from __future__ import annotations

import difflib
import os
import re
import threading
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path, PureWindowsPath

from ..core import path_guard
from ..core.encoding_utils import (
    decode_with,
    detect_encoding,
    sha256_bytes,
    split_source_lines,
)
from . import safe_editor
from .project_read import _load_profile_or_error

# ---- 错误码（本模块专属）----
ERROR_NON_ASCII_PATH = "NON_ASCII_PATH"              # rel_c_path / include_dir 含非 ASCII
ERROR_NOT_A_SOURCE_FILE = "NOT_A_SOURCE_FILE"        # rel_c_path 后缀不是 C 族源文件
ERROR_SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"          # rel_c_path 磁盘上不存在
ERROR_INCLUDE_DIR_NOT_FOUND = "INCLUDE_DIR_NOT_FOUND"  # include_dir 目录不存在
ERROR_INVALID_GROUP_NAME = "INVALID_GROUP_NAME"      # 组名非法（空/超长/XML 特殊字符）
ERROR_TARGET_NOT_FOUND = "TARGET_NOT_FOUND"          # active_target 在 .uvprojx 中不存在
ERROR_UVPROJX_MALFORMED = "UVPROJX_MALFORMED"        # .uvprojx 不是合法 XML
ERROR_ENCODING_MISMATCH = "ENCODING_DECLARATION_MISMATCH"  # 声明编码与实际字节不一致
ERROR_XML_DECL_UNSUPPORTED = "XML_DECLARATION_UNSUPPORTED"  # 声明编码不在支持清单
ERROR_UNSUPPORTED_ENCODING = "UNSUPPORTED_ENCODING"  # 探测为 binary
ERROR_ALREADY_REGISTERED = "ALREADY_REGISTERED"      # 源文件已在编译清单中
ERROR_ANCHOR_NOT_FOUND = "ANCHOR_NOT_FOUND"          # 字节级锚点（</Files>/Cads 等）缺失
ERROR_REVERT_CHECK_FAILED = "REVERT_CHECK_FAILED"    # "移除即还原"自检失败（已恢复备份）
# 与 safe_editor 同语义的错误码（字符串保持一致，直接引用其常量）
ERROR_PLAN_NOT_FOUND = safe_editor.ERROR_PLAN_NOT_FOUND
ERROR_PLAN_EXPIRED = safe_editor.ERROR_PLAN_EXPIRED
ERROR_PLAN_ALREADY_APPLIED = safe_editor.ERROR_PLAN_ALREADY_APPLIED
ERROR_USER_CONFIRMATION_REQUIRED = safe_editor.ERROR_USER_CONFIRMATION_REQUIRED
ERROR_CONCURRENT_MODIFICATION = safe_editor.ERROR_CONCURRENT_MODIFICATION
ERROR_BACKUP_FAILED = safe_editor.ERROR_BACKUP_FAILED
ERROR_WRITE_FAILED = safe_editor.ERROR_WRITE_FAILED
ERROR_ENCODING_NOT_REPRESENTABLE = safe_editor.ERROR_ENCODING_NOT_REPRESENTABLE

# 可登记的源文件后缀（FileType=1，C/C++ 源；头文件走 IncludePath 不进清单）
SOURCE_SUFFIXES: tuple[str, ...] = (".c", ".cpp", ".cxx", ".cc")
FILE_TYPE_C = 1

# 组名禁止的 XML 特殊字符与控制字符（不做自动转义：登记常规组名，异常输入拒绝）
_RE_XML_SPECIAL = re.compile(r'[<>&"\']')
_RE_CTRL_CHAR = re.compile(r"[\x00-\x1f\x7f]")

# XML 声明编码抽取（单字节编码可匹配；UTF-16/32 由 BOM 分支兜底）
_RE_XML_DECL_ENCODING = re.compile(
    rb'<\?xml[^>]*?encoding=["\']([A-Za-z0-9._\-]+)["\']')
# 支持的声明编码白名单（覆盖 detect_encoding 能判出的全部文本编码）
_XML_DECL_ALLOWED = {"utf-8", "gbk", "gb18030", "utf-16-le", "utf-16-be",
                     "utf-32-le", "utf-32-be"}
_BOM_PRECISE: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8"),
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
)

# ---- 内存计划表（MCP 服务进程内；重启即清空，与 safe_editor 同款可接受设计）----
_PLAN_STORE: dict[str, dict] = {}
_STORE_LOCK = threading.Lock()
_PLAN_TTL_SECONDS = 24 * 3600   # plan 生成后 24h 内未 apply 即过期
_MAX_PLANS = 256                # 防长期运行进程内存无限增长，超出淘汰最旧


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "allowed": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _expired(rec: dict) -> bool:
    age = (datetime.now() - rec["created_at"]).total_seconds()
    return age > _PLAN_TTL_SECONDS


# --------------------------------------------------------------------------
# 编码一致性校验（实测 UV4 挂死根因的门；plan/apply 双门）
# --------------------------------------------------------------------------

def _check_encoding_consistency(raw: bytes) -> tuple[str | None, dict | None]:
    """强制"XML 声明编码 与 实际字节"一致性校验。

    返回 (encoding, err)；err 非 None 时 encoding 为 None。规则：
    - BOM 是比声明更强的信号：有 BOM 时精确到 utf-8 / utf-16-le/be /
      utf-32-le/be；声明与 BOM 族别不一致直接判 MISMATCH；
    - 显式声明必须在支持清单内（覆盖 detect_encoding 能判出的全部文本编码）；
    - 最终按"生效编码"对全文件 strict 解码，失败即 MISMATCH——声明 UTF-8 但
      字节 GBK 是实测令 UV4 -b 挂死（120s 超时兜底）的组合，绝不允许写出；
    - 无 BOM 且无声明：按 XML 规范默认 UTF-8；
    - detect 判 binary 直接拒绝。
    返回的 encoding 同时用于后续 decode（diff）与插入条目的 encode。
    """
    if detect_encoding(raw) == "binary":
        return None, _err(ERROR_UNSUPPORTED_ENCODING,
                          "目标 .uvprojx 探测为二进制（binary），拒绝处理")
    m = _RE_XML_DECL_ENCODING.search(raw[:512])
    decl = (m.group(1).decode("ascii", errors="replace").strip().lower()
            if m else None)
    bom = None
    for pat, name in _BOM_PRECISE:
        if raw.startswith(pat):
            bom = name
            break

    if decl:
        if decl in ("utf-8", "utf8"):
            eff = "utf-8"
        elif decl in ("utf-16", "utf-16le", "utf-16-le"):
            eff = bom if bom in ("utf-16-le", "utf-16-be") else "utf-16-be"
        elif decl in ("utf-32", "utf-32le", "utf-32-le"):
            eff = bom if bom in ("utf-32-le", "utf-32-be") else "utf-32-be"
        else:
            eff = decl
        if eff not in _XML_DECL_ALLOWED:
            return None, _err(
                ERROR_XML_DECL_UNSUPPORTED,
                f"XML 声明编码 {decl!r} 不在支持清单 {sorted(_XML_DECL_ALLOWED)} "
                "内，拒绝写入（防止不可预期的编码行为）；请人工确认文件编码")
        if bom and bom.split("-")[0] != eff.split("-")[0]:
            return None, _err(
                ERROR_ENCODING_MISMATCH,
                f"BOM 表明编码为 {bom!r} 但 XML 声明为 {decl!r}，族别不一致；"
                "声明与实际字节不一致的 .uvprojx 会令 UV4 -b 挂死，拒绝写入")
    else:
        eff = bom or "utf-8"

    try:
        raw.decode(eff, errors="strict")
    except UnicodeDecodeError as e:
        return None, _err(
            ERROR_ENCODING_MISMATCH,
            f".uvprojx 编码一致性校验失败：声明编码 {decl!r} 但实际字节无法按 "
            f"{eff!r} 解码（{e}）。声明 UTF-8 但字节含 GBK 的文件实测会令 "
            "UV4 -b 直接挂死（120s 超时兜底），必须先修正编码才可登记/构建",
            declared_encoding=decl, effective_encoding=eff)
    return eff, None


# --------------------------------------------------------------------------
# 字节级锚点操作（plan 预演与 apply 重放共用同一实现，保证结果确定一致）
# --------------------------------------------------------------------------

def _eol_at(data: bytes, line_start: int) -> bytes:
    """取 line_start 起这一行使用的行尾（插入块逐行沿用，不统一文件行尾）。"""
    e = data.find(b"\n", line_start)
    if e == -1:
        # 最后一行无换行：沿用全文件主导行尾（无任何换行符时 LF）
        crlf = data.count(b"\r\n")
        lf = data.count(b"\n") - crlf
        cr = data.count(b"\r") - crlf
        best = max((crlf, b"\r\n"), (lf, b"\n"), (cr, b"\r"), key=lambda x: x[0])
        return best[1] if best[0] > 0 else b"\n"
    if e > line_start and data[e - 1:e] == b"\r":
        return b"\r\n"
    return b"\n"


def _indent_at(data: bytes, line_start: int) -> bytes:
    """取锚点行的前导空白（插入块按同风格缩进，2 空格递进）。"""
    e = data.find(b"\n", line_start)
    if e == -1:
        e = len(data)
    line = data[line_start:e]
    i = 0
    while i < len(line) and line[i:i + 1] in (b" ", b"\t"):
        i += 1
    return line[:i]


def _locate_target_span(data: bytes, target_esc: bytes) -> tuple[int, int]:
    """按字节定位 active_target 的块范围 [行首, 行尾后)。

    "<Target>" 与 "</Target>" 均以 '>' 锚定，不会误匹配 <TargetName> /
    <TargetOption> / <Targets> / </TargetOption> 等标签（与实测脚本同款锚定
    技巧）。找不到返回空元组。
    """
    tmark = b"<TargetName>" + target_esc + b"</TargetName>"
    try:
        ti = data.index(tmark)
        ts = data.rindex(b"<Target>", 0, ti)
        ts = data.rindex(b"\n", 0, ts) + 1
        te = data.index(b"</Target>", ti)
        nl = data.find(b"\n", te)
        te = (nl + 1) if nl != -1 else len(data)
    except ValueError:
        return ()
    return ts, te


def _build_file_entry_xml(op: dict, base_indent: bytes, eol: bytes,
                          enc: str) -> bytes:
    """构造与实测脚本同构的 <File> 块：File 行 = base+2 空格，叶子 = base+4。"""
    inner = base_indent + b"  "
    leaf = base_indent + b"    "
    return (
        inner + b"<File>" + eol
        + leaf + b"<FileName>" + op["file_name"].encode(enc) + b"</FileName>" + eol
        + leaf + b"<FileType>" + str(op["file_type"]).encode("ascii")
        + b"</FileType>" + eol
        + leaf + b"<FilePath>" + op["file_path"].encode(enc) + b"</FilePath>" + eol
        + inner + b"</File>" + eol
    )


def _fwd_one(data: bytes, op: dict, span: tuple[int, int],
             enc: str) -> tuple[bytes, tuple[bytes, bytes]]:
    """执行单个插入 op，返回 (新字节, (移除 frag, 还原 rep))。

    reverse 元组即"移除即还原"的逆操作：data.replace(frag, rep, 1) 精确撤回
    本 op 插入的内容（frag 在插入后的字节中必须恰好出现一次）。
    锚点缺失抛 ValueError，由调用方转 ANCHOR_NOT_FOUND。
    """
    if op["kind"] == "include_path":
        dir_b = op["include_dir"].encode(enc)
        cs = data.index(b"<Cads>", span[0], span[1])
        ip = data.index(b"<IncludePath>", cs, span[1])
        ipe = data.index(b"</IncludePath>", ip, span[1])
        if op["was_empty"]:
            ins = ip + len(b"<IncludePath>")
            new = data[:ins] + dir_b + data[ins:]
            return new, (b"<IncludePath>" + dir_b + b"</IncludePath>",
                         b"<IncludePath></IncludePath>")
        new = data[:ipe] + b";" + dir_b + data[ipe:]
        return new, (b";" + dir_b + b"</IncludePath>", b"</IncludePath>")

    # file_entry op：组存在 → 组内 </Files> 行首前插入条目（实测同款锚点）；
    # 组存在但无 <Files>（空组）→ </Group> 行首前包装一层 <Files>；
    # 组不存在 → </Groups> 行首前插入整个 <Group> 块（含条目）。
    if op["group_exists"]:
        gmark = b"<GroupName>" + op["group_name"].encode(enc) + b"</GroupName>"
        gi = data.index(gmark, span[0], span[1])
        ge = data.index(b"</Group>", gi, span[1])
        seg_in = data[gi:ge]
        fs_rel = seg_in.find(b"<Files>")
        if fs_rel >= 0:
            fe = data.index(b"</Files>", gi + fs_rel, ge)
            ls = data.rindex(b"\n", 0, fe) + 1
            entry = _build_file_entry_xml(op, _indent_at(data, ls),
                                          _eol_at(data, ls), enc)
            return data[:ls] + entry + data[ls:], (entry, b"")
        # 空组（如 "::CMSIS" 风格）：包装 <Files>
        ls = data.rindex(b"\n", 0, ge) + 1
        ind = _indent_at(data, ls)
        eol = _eol_at(data, ls)
        entry = _build_file_entry_xml(op, ind + b"  ", eol, enc)
        wrapper = (ind + b"  " + b"<Files>" + eol + entry
                   + ind + b"  " + b"</Files>" + eol)
        return data[:ls] + wrapper + data[ls:], (wrapper, b"")
    # 新建分组
    ge_all = data.index(b"</Groups>", span[0], span[1])
    ls = data.rindex(b"\n", 0, ge_all) + 1
    ind = _indent_at(data, ls)
    eol = _eol_at(data, ls)
    entry = _build_file_entry_xml(op, ind + b"    ", eol, enc)
    g, sub = ind + b"  ", ind + b"    "
    block = (
        g + b"<Group>" + eol
        + sub + b"<GroupName>" + op["group_name"].encode(enc) + b"</GroupName>" + eol
        + sub + b"<Files>" + eol
        + entry
        + sub + b"</Files>" + eol
        + g + b"</Group>" + eol
    )
    return data[:ls] + block + data[ls:], (block, b"")


def _forward_ops(data: bytes, ops: list[dict], span: tuple[int, int],
                 enc: str) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """按序执行全部 op（plan 预演与 apply 重放共用），返回 (新字节, 逆操作表)。"""
    out = data
    revs: list[tuple[bytes, bytes]] = []
    for op in ops:
        out, rev = _fwd_one(out, op, span, enc)
        revs.append(rev)
    return out, revs


def _revert_check(payload: bytes, base_raw: bytes,
                  revs: list[tuple[bytes, bytes]]) -> bool:
    """写入后"移除即还原"自检：按逆序移除刚插入的内容，须逐字节还原 base。

    每个 frag 必须在当前字节中恰好出现一次（唯一锚点、副作用不扩散的硬
    指标），最终结果与写入前 base_raw 逐字节全等。
    """
    chk = payload
    for frag, rep in reversed(revs):
        if chk.count(frag) != 1:
            return False
        chk = chk.replace(frag, rep, 1)
    return chk == base_raw


# --------------------------------------------------------------------------
# 工具 15a：plan_register_keil_source（纯只读内存计算，绝不写盘）
# --------------------------------------------------------------------------

def plan_register_keil_source(
    project_root: str,
    rel_c_path: str,
    group_name: str,
    include_dir: str | None = None,
    profile_path: str | None = None,
) -> dict:
    """生成 .uvprojx 登记计划（绝不写盘），等待 apply_register_keil_source 确认。

    校验（任一失败即整体拒绝，不生成 plan）：
      1. 工程画像加载 + path_guard.check_uvprojx_write_path——仅画像
         uvprojx_path 指定的编译清单文件可被本工具处理；
      2. rel_c_path：相对路径防穿越 → 纯 ASCII（实测中文路径经 UV4 命令行
         构建必失败）→ C 族源文件后缀 → 磁盘存在；
      3. include_dir（可选）：相对路径防穿越 → 纯 ASCII → 磁盘目录存在；
      4. group_name：非空、长度合理、无 XML 特殊字符与控制字符；
      5. .uvprojx 编码一致性（声明 vs 实际字节）+ XML 合法性；
      6. active_target 定位；rel_c_path 已在编译清单 → ALREADY_REGISTERED；
      7. 组不存在 → 计划新建分组；include_dir 已在 IncludePath → 跳过并告警。

    返回：ok / allowed / plan_id / base_sha256 / unified_diff / group_created /
      include_added 等；apply 分支凭 plan_id 执行（两步事务，无直写后门）。
    限制：计划仅存进程内存（服务重启失效，24h 未 apply 过期）。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    root = root.resolve()

    profile, perr = _load_profile_or_error(str(root), profile_path)
    if perr:
        return perr

    # 第 1 步：编译清单路径受控校验（写路径第 4 级；目标由画像 uvprojx_path 指定）
    dec = path_guard.check_uvprojx_write_path(root, profile.uvprojx_path, profile)
    if not dec.allowed:
        return _err(dec.error_code, dec.reason, matched_entry=dec.matched_entry)
    uvprojx_rel = dec.rel_path
    abs_uvprojx = Path(dec.abs_path)
    if not abs_uvprojx.is_file():
        return _err(path_guard.ERROR_FILE_NOT_FOUND,
                    f"编译清单文件不存在: {uvprojx_rel}", rel_path=uvprojx_rel)

    # 第 2 步：rel_c_path 校验
    try:
        rel_c_norm = path_guard.normalize_rel_path(rel_c_path)
    except path_guard.PathRejected as e:
        return _err(e.error_code, e.reason)
    if not rel_c_norm.isascii():
        return _err(ERROR_NON_ASCII_PATH,
                    f"rel_c_path 含非 ASCII 字符，拒绝登记（实测依据：含中文路径的"
                    f"源文件经 UV4 命令行构建时路径被系统 ANSI 页（GBK）转码，"
                    f"armclang 报 no such file or directory，exit=2）: {rel_c_norm}",
                    rel_path=rel_c_norm)
    if PureWindowsPath(rel_c_norm).suffix.lower() not in SOURCE_SUFFIXES:
        return _err(ERROR_NOT_A_SOURCE_FILE,
                    f"rel_c_path 后缀必须是 {' / '.join(SOURCE_SUFFIXES)} 之一"
                    f"（头文件走 IncludePath，不进编译清单）: {rel_c_norm}",
                    rel_path=rel_c_norm)
    try:
        abs_c = path_guard.resolve_inside_root(root, rel_c_norm)
    except path_guard.PathRejected as e:
        return _err(e.error_code, e.reason)
    if not abs_c.is_file():
        return _err(ERROR_SOURCE_NOT_FOUND,
                    f"rel_c_path 在磁盘上不存在，拒绝登记未落盘的源文件"
                    f"（先经 safe_editor 的 create 分支创建）: {rel_c_norm}",
                    rel_path=rel_c_norm)

    # 第 3 步：include_dir 校验（可选）
    abs_inc = None
    if include_dir is not None and str(include_dir).strip():
        try:
            inc_norm = path_guard.normalize_rel_path(str(include_dir))
        except path_guard.PathRejected as e:
            return _err(e.error_code, f"include_dir 非法：{e.reason}")
        if not inc_norm.isascii():
            return _err(ERROR_NON_ASCII_PATH,
                        f"include_dir 含非 ASCII 字符，拒绝（IncludePath 会进入 "
                        f"armclang 命令行，受 ANSI 页转码影响，同 rel_c_path 实测"
                        f"依据）: {inc_norm}")
        try:
            abs_inc = path_guard.resolve_inside_root(root, inc_norm)
        except path_guard.PathRejected as e:
            return _err(e.error_code, f"include_dir 非法：{e.reason}")
        if not abs_inc.is_dir():
            return _err(ERROR_INCLUDE_DIR_NOT_FOUND,
                        f"include_dir 在磁盘上不是目录: {inc_norm}")

    # 第 4 步：group_name 校验
    if not isinstance(group_name, str) or not group_name.strip():
        return _err(ERROR_INVALID_GROUP_NAME,
                    f"group_name 必须是非空字符串，收到 {group_name!r}")
    group_name = group_name.strip()
    if len(group_name) > 128:
        return _err(ERROR_INVALID_GROUP_NAME,
                    f"group_name 超过 128 字符上限（{len(group_name)}）")
    if _RE_XML_SPECIAL.search(group_name) or _RE_CTRL_CHAR.search(group_name):
        return _err(ERROR_INVALID_GROUP_NAME,
                    "group_name 含 XML 特殊字符（< > & \" '）或控制字符，拒绝"
                    "（本工具不做自动转义，请改用常规组名）")

    # 第 5 步：读 .uvprojx + 编码一致性 + XML 合法性
    try:
        raw = abs_uvprojx.read_bytes()
    except OSError as e:
        return _err(path_guard.ERROR_FILE_NOT_FOUND,
                    f"读取编译清单失败: {e}", rel_path=uvprojx_rel)
    enc, cerr = _check_encoding_consistency(raw)
    if cerr:
        return cerr
    try:
        xml_root = ET.fromstring(raw)
    except ET.ParseError as e:
        return _err(ERROR_UVPROJX_MALFORMED,
                    f".uvprojx 不是合法 XML（编码已通过一致性校验，结构异常）: {e}",
                    rel_path=uvprojx_rel)

    # 第 6 步：定位 active_target（字节锚点为准，ET 只读语义信息）
    target_esc = (profile.active_target or "").strip()
    if not target_esc:
        return _err(ERROR_TARGET_NOT_FOUND,
                    "工程画像 project.active_target 为空，无法定位写入目标")
    span = _locate_target_span(raw, target_esc.encode(enc))
    if not span:
        return _err(ERROR_TARGET_NOT_FOUND,
                    f"active_target {target_esc!r} 在 {uvprojx_rel} 中不存在"
                    f"（请核对画像配置与 .uvprojx 的 TargetName）",
                    active_target=target_esc)
    tgt_el = next((t for t in xml_root.iter("Target")
                   if (t.findtext("TargetName") or "").strip() == target_esc),
                  None)
    if tgt_el is None:  # 字节层命中而 ET 层未命中：防御性拒绝
        return _err(ERROR_UVPROJX_MALFORMED,
                    f"active_target {target_esc!r} 字节锚点命中但 ElementTree "
                    "解析未命中，文件结构异常，拒绝处理")

    # 第 7 步：ALREADY_REGISTERED（等价路径判定： FilePath 相对清单目录解析后
    # 与 rel_c_path 的绝对路径比对——normpath 消解 "../" 组件，normcase 兼容
    # 正/反斜杠与 Windows 大小写差异）
    uvprojx_dir = abs_uvprojx.parent
    want = os.path.normcase(os.path.normpath(str(abs_c)))
    for g in tgt_el.iter("Group"):
        gname = (g.findtext("GroupName") or "").strip()
        for f in g.iter("File"):
            fp = (f.findtext("FilePath") or "").strip()
            if not fp:
                continue
            cand = os.path.normcase(os.path.normpath(
                str(Path(uvprojx_dir, PureWindowsPath(fp)))))
            if cand == want:
                return _err(ERROR_ALREADY_REGISTERED,
                            f"{rel_c_norm} 已在 active_target {target_esc!r} 的编译"
                            f"清单中（现有条目 FilePath={fp!r}，组 {gname!r}），"
                            "拒绝重复登记",
                            rel_path=rel_c_norm, existing_filepath=fp,
                            group_of_existing=(gname or None))

    # 第 8 步：组存在性 + include 已含判断（构造插入 op）
    warnings: list[str] = []
    group_names = [(g.findtext("GroupName") or "").strip()
                   for g in tgt_el.iter("Group")]
    group_exists = group_name in group_names
    if not group_exists:
        warnings.append(f"分组 {group_name!r} 不存在，apply 时将新建分组（含该 "
                        "文件的 <Files> 列表）")

    ops: list[dict] = [{
        "kind": "file_entry",
        "group_name": group_name,
        "group_exists": group_exists,
        "file_name": PureWindowsPath(rel_c_norm).name,
        "file_path": os.path.relpath(str(abs_c), str(uvprojx_dir)).replace("\\", "/"),
        "file_type": FILE_TYPE_C,
    }]
    if not group_name.isascii():
        warnings.append("group_name 含非 ASCII 字符（组名不进命令行，XML 层面"
                        "安全；实测仅 FilePath/IncludePath 受 ANSI 页转码影响）")

    include_added = None
    if abs_inc is not None:
        inc_xml = os.path.relpath(str(abs_inc), str(uvprojx_dir)).replace("\\", "/")
        cur_ip = (tgt_el.findtext("./TargetOption/TargetArmAds/Cads/"
                                  "VariousControls/IncludePath") or "")
        existing = [p.strip().lower() for p in cur_ip.split(";") if p.strip()]
        if inc_xml.lower() in existing:
            include_added = False
            warnings.append(f"IncludePath 已包含 {inc_xml!r}，跳过追加（不重复写）")
        else:
            include_added = True
            ops.append({"kind": "include_path", "include_dir": inc_xml,
                        "was_empty": (cur_ip.strip() == "")})

    # 第 9 步：预演插入（纯内存；锚点缺失在此暴露）+ 生成 diff
    try:
        new_bytes, _revs = _forward_ops(raw, ops, span, enc)
    except ValueError as e:
        return _err(ERROR_ANCHOR_NOT_FOUND,
                    f"字节级锚点定位失败（.uvprojx 结构与预期不符）：{e}；"
                    "拒绝写入，请人工检查清单结构", rel_path=uvprojx_rel)

    base_lines = split_source_lines(decode_with(raw, enc))
    new_lines = split_source_lines(decode_with(new_bytes, enc))
    diff_text = "\n".join(difflib.unified_diff(
        base_lines, new_lines,
        fromfile=f"a/{uvprojx_rel}", tofile=f"b/{uvprojx_rel}", lineterm=""))

    plan_id = str(uuid.uuid4())
    record = {
        "plan_id": plan_id,
        "created_at": datetime.now(),
        "project_root": str(root),
        "uvprojx_rel": uvprojx_rel,
        "abs_path": str(abs_uvprojx),
        "base_sha256": sha256_bytes(raw),
        "encoding": enc,
        "active_target": target_esc,
        "rel_c_path": rel_c_norm,
        "group_name": group_name,
        "ops": ops,
        "consumed": False,
    }
    with _STORE_LOCK:
        if len(_PLAN_STORE) >= _MAX_PLANS:
            oldest = min(_PLAN_STORE.values(), key=lambda r: r["created_at"])
            _PLAN_STORE.pop(oldest["plan_id"], None)
        _PLAN_STORE[plan_id] = record

    file_op = ops[0]
    return {
        "ok": True,
        "allowed": True,
        "plan_id": plan_id,
        "uvprojx_path": uvprojx_rel,
        "active_target": target_esc,
        "rel_c_path": rel_c_norm,
        "group_name": group_name,
        "group_created": (not group_exists),
        "file_entry": {
            "file_name": file_op["file_name"],
            "file_path": file_op["file_path"],
            "file_type": file_op["file_type"],
        },
        "include_added": include_added,   # None=未请求 / True=追加 / False=已含跳过
        "base_sha256": record["base_sha256"],
        "unified_diff": diff_text,
        "encoding": enc,
        "plan_note": ("计划仅存进程内存（服务重启即失效，24h 未 apply 过期）；"
                      "apply 前编译清单若被改动将被拒绝（CONCURRENT_MODIFICATION）；"
                      "本工具绝不写盘。apply 成功后可用 rollback_source_edit 凭 "
                      "snapshot_id 回滚编译清单改动"),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# 工具 15b：apply_register_keil_source（写盘入口；先备份且验证，后写入）
# --------------------------------------------------------------------------

def apply_register_keil_source(plan_id: str, user_confirmed: bool = False) -> dict:
    """执行已确认的登记计划。执行顺序固定，每步失败立即中止：

      1. plan_id 必须在内存计划表中且未过期、未被消费（成功后标记 consumed，
         重复 apply 报 PLAN_ALREADY_APPLIED）；
      2. 显式 user_confirmed=true（两步事务，与 safe_editor 同一确认节奏）；
      3. 二次 SHA-256 比对防并发覆盖（plan 后清单被改 → CONCURRENT_MODIFICATION，
         不消费 plan，恢复基线后可重试）；
      4. 编码一致性二次校验（防御纵深；与 plan 同门）；
      5. 按原编码重放字节级锚点插入构造新字节（条目装不下原编码即整体拒绝，
         不转码；锚点缺失即拒绝）；
      6. 备份原清单至 .ai_backup/{timestamp}_{plan_id}/{原相对路径}，备份写盘
         后重读校验 SHA-256 通过才允许动目标文件；
      7. 写入 + 写后重读哈希校验；
      8. "移除即还原"字节级自检（读回 → 按锚点移除刚插入内容 → 与写入前逐
         字节比较）；失败立即从备份恢复原文件并报 REVERT_CHECK_FAILED；
      9. 登记 safe_editor 快照表（rollback_source_edit 可回滚），返回
         snapshot_id 与新 SHA-256。
    """
    if not isinstance(plan_id, str) or not plan_id.strip():
        return _err(ERROR_PLAN_NOT_FOUND,
                    "plan_id 为空，必须传 plan_register_keil_source 返回的 plan_id")
    with _STORE_LOCK:
        rec = _PLAN_STORE.get(plan_id)
        if rec is not None and rec.get("consumed"):
            return _err(ERROR_PLAN_ALREADY_APPLIED,
                        f"plan {plan_id} 已成功执行过一次，拒绝重复 apply"
                        "（防重复写盘）；如需再次登记请重新 plan")
        if rec is not None and _expired(rec):
            _PLAN_STORE.pop(plan_id, None)
            return _err(ERROR_PLAN_EXPIRED,
                        f"plan {plan_id} 生成后超过 "
                        f"{_PLAN_TTL_SECONDS // 3600} 小时未执行，已过期作废；"
                        "请基于最新清单状态重新 plan", plan_id=plan_id)
    if rec is None:
        return _err(ERROR_PLAN_NOT_FOUND,
                    f"内存计划表中不存在 plan_id {plan_id!r}（计划仅存进程内存，"
                    "服务重启后失效需重新 plan；或 plan 已过期/从未生成）")
    if user_confirmed is not True:
        return _err(ERROR_USER_CONFIRMATION_REQUIRED,
                    "apply_register_keil_source 必须显式传 user_confirmed=true"
                    "（plan 与 apply 强制两步，确认动作属用户授权，不可默认放行）",
                    plan_id=plan_id)

    abs_uvprojx = Path(rec["abs_path"])
    uvprojx_rel = rec["uvprojx_rel"]
    enc = rec["encoding"]

    # 第 3 步：二次哈希比对，防并发覆盖
    if not abs_uvprojx.is_file():
        return _err(ERROR_CONCURRENT_MODIFICATION,
                    f"编译清单在 plan 生成后已不存在（被删除/移动），拒绝执行: "
                    f"{uvprojx_rel}", rel_path=uvprojx_rel)
    try:
        raw = abs_uvprojx.read_bytes()
    except OSError as e:
        return _err(ERROR_CONCURRENT_MODIFICATION,
                    f"读取编译清单失败，无法核对基线哈希: {e}", rel_path=uvprojx_rel)
    cur_sha = sha256_bytes(raw)
    if cur_sha != rec["base_sha256"]:
        return _err(ERROR_CONCURRENT_MODIFICATION,
                    f"编译清单在 plan 生成后被修改（当前 sha256={cur_sha[:16]}…，"
                    f"plan 基线={rec['base_sha256'][:16]}…），拒绝静默覆盖；"
                    "请基于最新清单重新 plan", rel_path=uvprojx_rel,
                    current_sha256=cur_sha, base_sha256=rec["base_sha256"])

    # 第 4 步：编码一致性二次校验（防御纵深：与 plan 同门，绝不放行不一致文件）
    _, cerr = _check_encoding_consistency(raw)
    if cerr:
        return cerr

    # 第 5 步：重放字节级锚点插入，构造新字节（装不下原编码即整体拒绝，不转码）
    span = _locate_target_span(raw, rec["active_target"].encode(enc))
    if not span:
        return _err(ERROR_ANCHOR_NOT_FOUND,
                    f"active_target {rec['active_target']!r} 字节锚点定位失败"
                    "（与 plan 基线哈希一致却找不到，文件结构异常），拒绝写入")
    try:
        for op in rec["ops"]:
            for text_field in ("group_name", "file_name", "file_path",
                               "include_dir"):
                if isinstance(op.get(text_field), str):
                    op[text_field].encode(enc)  # 装不下会在 plan 阶段已拒，此处兜底
        payload, revs = _forward_ops(raw, rec["ops"], span, enc)
    except UnicodeEncodeError as e:
        return _err(ERROR_ENCODING_NOT_REPRESENTABLE,
                    f"插入条目无法按原编码 {enc!r} 编码（保持原编码是硬约束，"
                    f"不做编码转换）：{e}", rel_path=uvprojx_rel, encoding=enc)
    except ValueError as e:
        return _err(ERROR_ANCHOR_NOT_FOUND,
                    f"字节级锚点定位失败（.uvprojx 结构与 plan 预演不符）：{e}",
                    rel_path=uvprojx_rel)

    # 第 6 步：备份（写盘后校验通过才允许动目标文件）
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_id = f"{ts}_{plan_id}"
    backup_dir = Path(rec["project_root"]) / ".ai_backup" / snapshot_id
    backup_file = backup_dir.joinpath(*uvprojx_rel.split("/"))
    try:
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        backup_file.write_bytes(raw)
        checked = sha256_bytes(backup_file.read_bytes())
    except OSError as e:
        return _err(ERROR_BACKUP_FAILED,
                    f"备份编译清单失败（已中止，目标文件未被修改）: {e}",
                    rel_path=uvprojx_rel)
    if checked != cur_sha:
        return _err(ERROR_BACKUP_FAILED,
                    "备份写入后校验哈希与原文不一致，已中止（目标文件未被修改）；"
                    "请检查磁盘后重试", rel_path=uvprojx_rel)

    # 第 7 步：写入目标 + 写后校验
    try:
        abs_uvprojx.write_bytes(payload)
        written = abs_uvprojx.read_bytes()
    except OSError as e:
        return _err(ERROR_WRITE_FAILED,
                    f"写入编译清单失败: {e}（原清单备份已保留于 {backup_dir}，"
                    "可用 rollback 或人工恢复）", rel_path=uvprojx_rel)
    new_sha = sha256_bytes(written)
    if new_sha != sha256_bytes(payload):
        return _err(ERROR_WRITE_FAILED,
                    "写后重读哈希与预期不一致（磁盘异常？），请人工检查文件与备份",
                    rel_path=uvprojx_rel)

    # 第 8 步："移除即还原"字节级自检；失败立即恢复备份原字节
    if not _revert_check(written, raw, revs):
        try:
            abs_uvprojx.write_bytes(raw)
            restored = sha256_bytes(abs_uvprojx.read_bytes())
        except OSError as e:
            return _err(ERROR_REVERT_CHECK_FAILED,
                        f"写入后自检失败，且自动恢复备份失败（{e}）；原清单备份"
                        f"仍在 {backup_file}，请立即人工检查与恢复",
                        rel_path=uvprojx_rel)
        ok_restore = restored == cur_sha
        return _err(ERROR_REVERT_CHECK_FAILED,
                    "写入后\"移除即还原\"自检失败（锚点定位不可逆或副作用扩散），"
                    "已自动从备份恢复原清单字节" +
                    ("（恢复校验通过，文件已回到基线）" if ok_restore else
                     "（但恢复后哈希仍与基线不一致，请立即人工核对！）"),
                    rel_path=uvprojx_rel,
                    restored_sha256=restored if ok_restore else None)

    # 第 9 步：登记快照（复用 safe_editor 的备份/回滚体系），标记消费
    now = datetime.now()
    rec["consumed"] = True
    rec["consumed_at"] = now
    safe_editor.register_snapshot(snapshot_id, {
        "snapshot_id": snapshot_id,
        "plan_id": plan_id,
        "created_at": now,
        "project_root": rec["project_root"],
        "rel_path": uvprojx_rel,
        "abs_path": str(abs_uvprojx),
        "operation": "modify",
        "backup_dir": str(backup_dir),
        "backup_file": str(backup_file),
        "backup_sha256": cur_sha,
        "new_sha256": new_sha,
    })

    file_op = rec["ops"][0]
    inc_op = next((o for o in rec["ops"] if o["kind"] == "include_path"), None)
    return {
        "ok": True,
        "snapshot_id": snapshot_id,
        "plan_id": plan_id,
        "uvprojx_path": uvprojx_rel,
        "active_target": rec["active_target"],
        "rel_c_path": rec["rel_c_path"],
        "group_name": rec["group_name"],
        "group_created": (not file_op["group_exists"]),
        "file_entry": {"file_name": file_op["file_name"],
                       "file_path": file_op["file_path"],
                       "file_type": file_op["file_type"]},
        "include_added": (bool(inc_op) if inc_op else None),
        "new_sha256": new_sha,
        "backup_path": backup_file.relative_to(rec["project_root"]).as_posix(),
        "revert_self_check": True,
        "encoding": enc,
        "note": ("编译清单已登记完成；源文件内容未被本工具触碰。清单改动已备份"
                 "至 .ai_backup/（可用 rollback_source_edit 凭 snapshot_id 回滚）；"
                 "清单编码一致性已通过（声明与字节一致），此时才允许调用 "
                 "run_keil_build 验证编译"),
    }


# --------------------------------------------------------------------------
# 测试辅助与 MCP schema
# --------------------------------------------------------------------------

def _reset_stores() -> None:
    """清空内存计划表（pytest 用例间隔离用）。"""
    with _STORE_LOCK:
        _PLAN_STORE.clear()


PLAN_REGISTER_KEIL_SOURCE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "rel_c_path": {"type": "string",
                       "description": "相对工程根的 C 源文件路径（必须已存在于磁盘、"
                                      "纯 ASCII；正/反斜杠均可）"},
        "group_name": {"type": "string",
                       "description": "目标编译分组名（不存在则新建分组）"},
        "include_dir": {"type": "string",
                        "description": "可选：相对工程根的目录，追加进 active_target "
                                       "的 Cads/IncludePath（已含则跳过）"},
        "profile_path": {"type": "string",
                         "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下"},
    },
    "required": ["project_root", "rel_c_path", "group_name"],
}

PLAN_REGISTER_KEIL_SOURCE_DESCRIPTION = (
    "生成 Keil 编译清单（.uvprojx）登记计划（绝不写盘）：校验源文件已落盘且纯 "
    "ASCII、强制 XML 声明编码与实际字节一致性（声明 UTF-8 但字节 GBK 的文件会"
    "令 UV4 -b 挂死，拒绝）、已在清单则拒（ALREADY_REGISTERED）。返回 plan_id、"
    "base_sha256、unified_diff；组不存在则计划新建分组，include_dir 可选追加。"
    "必须先 plan 再 apply（两步事务）。"
)

APPLY_REGISTER_KEIL_SOURCE_SCHEMA = {
    "type": "object",
    "properties": {
        "plan_id": {"type": "string",
                    "description": "plan_register_keil_source 返回的计划 ID"},
        "user_confirmed": {"type": "boolean",
                           "description": "必须显式传 true，代表用户已确认执行写入"},
    },
    "required": ["plan_id", "user_confirmed"],
}

APPLY_REGISTER_KEIL_SOURCE_DESCRIPTION = (
    "执行已确认的 .uvprojx 登记计划：二次 SHA-256 防并发覆盖 → 编码一致性二次"
    "校验 → 按原编码字节级锚点插入（装不下即整体拒绝，不转码）→ 备份至 "
    ".ai_backup/{timestamp}_{plan_id}/ 并校验 → 写入 → \"移除即还原\"字节级自检"
    "（失败自动恢复）。返回 snapshot_id 与新 SHA-256；可用 rollback_source_edit "
    "回滚。只登记编译清单，不改源文件内容。"
)
