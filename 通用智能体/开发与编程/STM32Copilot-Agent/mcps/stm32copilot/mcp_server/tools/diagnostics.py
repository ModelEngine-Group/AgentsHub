# -*- coding: utf-8 -*-
"""工具 9 / 10：read_build_log、check_static_rules（纯只读）。

read_build_log：
- 日志自动发现：工程根下搜索 build*.log（按 mtime 最新），后备
  *.build_log.htm；都找不到返回 LOG_NOT_FOUND，绝不静默返回空结果。
- 日志与 .map 天然产出在 MDK-ARM / Objects / Listings（path_guard 系统
  黑名单目录），内部读取走 check_build_artifact_path——任务 6 引入的
  check_internal_read_path 同族变体（越界与备份照拒，仅产物后缀放行）。
- 诊断行格式核实说明（2026-11-28 本机实测，非凭空推断）：用与被控工程
  日志顶部 "Using Compiler 'V6.24'" 同版本的本机编译器（Arm Compiler 6.24
  的 armclang.exe / armlink.exe / armasm.exe 与 AC5 的 armcc.exe）各触发
  真实错误样本，得到五种真实输出格式：
    AC6 armclang:  bad.c:1:29: error: use of undeclared identifier 'x'
                   bad.c:3:30: warning: unused variable 'y' [-Wunused-variable]
                   （附源码回显与 ^ 指示续行；汇总 "2 errors generated."）
    AC5 armcc:     "bad.c", line 1: Error:  #20: identifier "x" is undefined
                   （注意 Error: 后双空格；汇总 "bad.c: 0 warnings, 1 error"）
    AC5 armcc --diag_style=ide:
                   ac5_bad.c(1,29) : error  #20: identifier "x" is undefined
                   （小写 severity、括号带列号、error 与 # 编号间双空格——
                   MDK 构建输出常见的 "main.c(42): error: ..." 即此族）
    AC5 armcc --diag_style=gnu:
                   ac5_bad.c:1:29: Error:  #20: identifier "x" is undefined
                   （clang 行形状但 severity 大写带 # 编号，由 AC6 正则的
                   大小写兼容分支与消息头编号提取覆盖）
    armasm:        "startup.s", line 2 (column 5): Error: A1163E: Unknown opcode
                   及无定位形式 Warning: A1950W: ...（汇总 "1 Error, 1 Warning"）
    armlink:       Error: L6200E: Symbol s multiply defined (by a.o and b.o).
                   （Keil 构建输出常带 ".\\<输出>.axf: " 前缀，正则按可选处理）
- .map 内存占用模块解析的主路径（image_component_sizes）已于 2026-11-29
  用真实样本核实（被控工程当日实测构建首次产出 MDK-ARM/linggou(z)/
  linggou(z).map，Grand Totals 与日志 Program Size 行逐字段一致；据此修正
  了旧实现停在 Object Totals、漏掉库成员段的截断缺陷）。'Memory Map of
  the image' 回退路径仍无真实样本，该局限在代码注释与 map.note 中如实标注。

check_static_rules：规则引擎/调度器（规范第六章 Static Rule Plugins）。
扫描 mcp_server/rules/ 下全部规则模块逐条执行，汇总 Finding（含去重指纹）。
target_paths 默认范围复用 get_symbol 的 _build_default_scope_files
（生效 Target 编译清单 ∪ writable/guarded 目录源文件，黑名单硬拦截），
显式 target_paths 复用 _build_custom_scope_files——不重新发明范围逻辑。
初始规则：isr_blocking（ISR 内阻塞调用）、volatile_check（ISR 共享变量
缺 volatile），均为方案文档点名的真实嵌入式缺陷类型。

run_keil_build（M2 首个工具，本项目首个有真实副作用的工具）：封装
UV4.exe -b 单次构建调用（subprocess.run 列表参数 + shell=False，能正确
等待 GUI 子进程退出码；os.system/shell=True 在路径含括号/空格/中文的
场景不可靠）。三件套事实为 2026-11-29 本机 linggou(z) 实测：成功
exit_code=0；全量 56 源文件约 5 秒、增量约 1 秒；UV4 主界面自动关闭
无需人工点击。本工具只触发构建与生成时间戳日志（绝不覆盖已有文件），
不读写任何源码/.uvprojx/.ioc/.yaml 内容；单次调用不自动重试
（retries_used 恒 0，方案文档的 max_retries=3 属上层闭环职责）；
构建结果摘要直接复用 read_build_log 的解析，不另写一套日志解析。
"""

from __future__ import annotations

import fnmatch
import math
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from ..adapters.keil_stm32 import KeilAdapter
from ..core import path_guard
from ..core.encoding_utils import decode_with, detect_encoding, split_source_lines
from ..core.profile_store import ProfileError, load_profile
from ..rules import (
    MAX_FINDINGS,
    RuleContext,
    SourceUnit,
    load_rule_modules,
    make_finding,
)
from .project_read import (
    _build_custom_scope_files,
    _build_default_scope_files,
    _resolve_active_target,
)

# 输出上限保护（防异常巨型日志/规则输出刷屏）
_MAX_DIAGNOSTICS = 500     # 单次返回的结构化报错条数上限
_MAX_MAP_MODULES_TOP = 10  # Top 内存占用模块数
_WALK_MAX_FILES = 5000     # 自动发现的遍历文件数上限
_SKIPPED_LIMIT = 100       # skipped_files 输出上限（同 get_symbol 口径）
_MAX_MAP_ROWS = 2000       # map 章节行数上限

# 自动发现遍历剪枝（仅明显无关的目录；MDK-ARM/Objects/Listings 正是
# 日志所在目录，绝不可剪）
_WALK_PRUNE_DIRS = frozenset({".git", ".svn", "__pycache__"})

# ---- 日志解析正则（格式来源见模块 docstring 的实测说明）----

# 结尾汇总行（真实日志验证）："linggou(z)\linggou(z).axf" - 0 Error(s), 0 Warning(s).
_RE_SUMMARY = re.compile(
    r'"(?P<axf>[^"\n]+\.axf)"\s*-\s*(?P<err>\d+)\s*Error\(s\),\s*'
    r"(?P<warn>\d+)\s*Warning\(s\)")

# 编译器版本横幅（真实日志验证）：*** Using Compiler 'V6.24', folder: '...'
_RE_COMPILER = re.compile(r"\*\*\*\s*Using Compiler\s*'(?P<ver>[^']+)'")

# Program Size（真实日志验证；字段为空格分隔的 "<名>=<数>"，行尾可有空格）：
#   Program Size: Code=63606 RO-data=1626 RW-data=156 ZI-data=27764
_RE_PROGRAM_SIZE = re.compile(r"^\s*Program Size:\s*(.+?)\s*$")
_RE_SIZE_PAIR = re.compile(r"([A-Za-z][\w-]*)\s*=\s*(\d+)")

# AC6 armclang（实测 V6.24）：file:line:col: severity: message（[-Wflag] 可选尾注）。
# severity 同时接受大写（覆盖实测的 AC5 armcc --diag_style=gnu 变体：clang 行
# 形状但 "Error:" 大写）；输出统一转小写。
_RE_AC6 = re.compile(
    r"^(?P<file>[^:\n]+?):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<sev>fatal error|error|warning|Fatal error|Error|Warning):\s*(?P<msg>.+)$")
_RE_AC6_CODE = re.compile(r"\[(-W[\w-]+)\]\s*$")
# 消息头的 # 编号（覆盖 AC5 --diag_style=gnu 变体的 "#20: message" 头）
_RE_MSG_HEAD_CODE = re.compile(r"^(#[0-9]+(?:-[DWE])?):\s*")

# AC5 armcc --diag_style=ide（实测）：ac5_bad.c(1,29) : error  #20: identifier ...
# （小写 severity、括号行号+可选列号、"error" 与编号间可隔空格；MDK 常见的
# "main.c(42): error: ..." 即此族）
_RE_AC5_IDE = re.compile(
    r"^(?P<file>[^:\n]+?)\((?P<line>\d+)(?:,(?P<col>\d+))?\s*\)\s*:\s*"
    r"(?P<sev>fatal error|error|warning|remark)\s*"
    r"(?:(?P<code>#[0-9]+(?:-[DWE])?|[A-Z][0-9]+[A-Z]?[WE]?):\s*)?"
    r"(?P<msg>.*)$")

# AC5 armcc（实测）：  "bad.c", line 1: Error:  #20: identifier "x" is undefined
# armasm 定位行（实测）："bad_asm.s", line 2 (column 5): Error: A1163E: ...
# 两者同构（引号文件名 + line N + 可选 column + 大写 Severity + 编号），合并一条：
# 编号 #NNN[-DWE]（armcc）或 A####E/W（armasm）
_RE_AC5 = re.compile(
    r'^"(?P<file>[^"\n]+)",\s*line\s+(?P<line>\d+)'
    r"(?:\s*\(\s*column\s+(?P<col>\d+)\s*\))?:\s*"
    r"(?P<sev>Fatal error|Error|Warning|Remark):\s*"
    r"(?:(?P<code>#[0-9]+(?:-[DWE])?|[A-Z][0-9]+[A-Z]?[WE]?):\s*)?"
    r"(?P<msg>.*)$")

# armasm 无定位行（实测）：Warning: A1950W: ... / Fatal error: A9912E: ...
_RE_ARMASM_BARE = re.compile(
    r"^(?P<sev>Fatal error|Error|Warning):\s*"
    r"(?P<code>A[0-9]+[A-Z]?[WE]?):\s*(?P<msg>.+)$")

# armlink（实测）：Error: L6200E: ... ；编号尾字母 E=error / W=warning /
# U=unrecoverable（实测样本 L6200E / L6320W 形态）。Keil 构建输出常带
# ".\\<输出>.axf: " 前缀（按可选处理）。要求 L 编号存在——避免误吃
# "xxx.c: 0 warnings, 1 error" 这类 AC5 单文件汇总行
_RE_ARMLINK = re.compile(
    r"^(?:(?P<file>[^:\n]+):\s*)?(?P<sev>Error|Warning):\s*"
    r"(?P<code>L[0-9]+[EWU]):\s*(?P<msg>.+)$")

# ---- .map 解析正则（未经真实样本验证，基于 ARM 链接器标准 map 格式）----

# Image component sizes 数据行：6 个数字 + 对象名。
# 列序（ARM 标准表头 "Code (inc. data)  RO Data  RW Data  ZI Data  Debug"）：
# code, inc_data, ro, rw, zi, debug——inc_data 单独列出不计入总量
_MAP_ROW_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.+?)\s*$")
# Memory Map 章节段行：.text  0x08000178  Section  1256  main.o(.text)
_MAP_SECTION_RE = re.compile(
    r"^\s*(\.[\w.]+)\s+0x[0-9a-fA-F]+\s+Section\s+(\d+)\s+(\S+?)\((.+?)\)\s*$")
# 段名 → 聚合字典键（.text 段族 → Code，只读段 → RO，可写初始化 → RW，
# 零初始化 → ZI；键名与 _parse_memory_map 的 entry 初始键一致）
_SECTION_CLASS = {
    ".text": "code", ".icode": "code", ".iwv": "code", ".ivt": "code",
    ".rodata": "ro_data", ".constdata": "ro_data", ".conststring": "ro_data",
    ".data": "rw_data", ".rwdata": "rw_data",
    ".bss": "zi_data", ".zi": "zi_data",
}

_FLASH_RAM_NOTE = (
    "flash_total = Code + RO-data + RW-data、ram_total = RW-data + ZI-data "
    "为推导值（Keil 惯例口径），其余字段为日志原文转录")


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _load_profile_or_error(project_root: str, profile_file: str | None):
    try:
        return load_profile(project_root, profile_file), None
    except ProfileError as e:
        return None, _err(e.code, e.message)


def _iso_mtime(mtime: float) -> str:
    return datetime.fromtimestamp(mtime).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# 工具 9：read_build_log
# --------------------------------------------------------------------------

def _discover_build_artifacts(root: Path, profile, patterns: tuple[str, ...]) -> list[dict]:
    """工程根下按文件名模式发现构建产物，全部候选过 check_build_artifact_path。

    返回按 mtime 新→旧排序的候选列表（rel_path / abs / mtime），异常
    stat 的条目跳过；遍历文件数超 _WALK_MAX_FILES 即止（防巨型工程失控）。
    """
    candidates: list[dict] = []
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d.lower() not in _WALK_PRUNE_DIRS]
        for fn in filenames:
            lower = fn.lower()
            if not any(fnmatch.fnmatchcase(lower, p) for p in patterns):
                continue
            seen += 1
            if seen > _WALK_MAX_FILES:
                return candidates
            abs_f = Path(dirpath) / fn
            rel = os.path.relpath(str(abs_f), str(root)).replace("\\", "/")
            dec = path_guard.check_build_artifact_path(str(root), rel, profile)
            if not dec.allowed:
                continue  # 非产物后缀 / 备份 / 其他黑名单目录：预期内拦截
            try:
                mtime = abs_f.stat().st_mtime
            except OSError:
                continue
            candidates.append({"rel_path": dec.rel_path,
                               "abs_path": str(abs_f), "mtime": mtime})
    candidates.sort(key=lambda c: -c["mtime"])
    return candidates


def _read_text_unit(abs_path: Path) -> tuple[str | None, str | None]:
    """读取文件并解码（编码探测走 encoding_utils，与 read_source 同款）。

    返回 (text, error_code)：失败时 text 为 None 并给出错误码。
    """
    try:
        raw = abs_path.read_bytes()
    except OSError:
        return None, "READ_LOG_FAILED"
    enc = detect_encoding(raw)
    if enc == "binary":
        return None, "READ_LOG_FAILED"
    return decode_with(raw, enc), None


def _strip_html(text: str) -> str:
    """把 Keil 构建输出 .htm（Tags 包裹的纯文本报告）剥成纯文本再解析。"""
    return re.sub(r"<[^>]+>", "", text)


def _match_diagnostic_line(line: str) -> dict | None:
    """单行诊断匹配：AC6 → AC5 定位行 → AC5-ide 括号行 → armasm 无定位 → armlink。

    各格式互斥（文件段/编号段形状不同，见模块 docstring 实测样本）；
    源码回显与 ^ 指示续行不含任何格式特征，天然不匹配。
    解析不到的字段按规范给 null（None），不中断整体解析。
    """
    m = _RE_AC6.match(line)
    if m is not None:
        msg = m.group("msg")
        code = None
        cm = _RE_AC6_CODE.search(msg)
        if cm is not None:
            code = cm.group(1)
            msg = msg[:cm.start()].rstrip()
        else:
            hm = _RE_MSG_HEAD_CODE.match(msg)
            if hm is not None:
                code = hm.group(1)
                msg = msg[hm.end():]
        return {"file": m.group("file"), "line": int(m.group("line")),
                "col": int(m.group("col")), "severity": m.group("sev").lower(),
                "code": code, "message": msg}
    m = _RE_AC5.match(line)
    if m is not None:
        return {"file": m.group("file"), "line": int(m.group("line")),
                "col": int(m.group("col")) if m.group("col") else None,
                "severity": m.group("sev").lower(), "code": m.group("code"),
                "message": m.group("msg")}
    m = _RE_AC5_IDE.match(line)
    if m is not None:
        return {"file": m.group("file"), "line": int(m.group("line")),
                "col": int(m.group("col")) if m.group("col") else None,
                "severity": m.group("sev").lower(), "code": m.group("code"),
                "message": m.group("msg")}
    m = _RE_ARMASM_BARE.match(line)
    if m is not None:
        return {"file": None, "line": None, "col": None,
                "severity": m.group("sev").lower(), "code": m.group("code"),
                "message": m.group("msg")}
    m = _RE_ARMLINK.match(line)
    if m is not None:
        return {"file": m.group("file"), "line": None, "col": None,
                "severity": m.group("sev").lower(), "code": m.group("code"),
                "message": m.group("msg")}
    return None


def _parse_build_log_text(text: str) -> dict:
    """构建日志文本 → 结构化解析结果（纯函数，便于合成样本直测）。

    error/warning 总数优先取结尾汇总行（权威计数，真实日志验证）；无
    汇总行时回退逐条诊断计数并在 counts_source 标注。
    """
    lines = text.splitlines()

    summary = None
    for line in lines:
        m = _RE_SUMMARY.search(line)
        if m is not None:
            summary = m  # 多 Target / 多次构建日志取末次汇总

    compiler_version = None
    for line in lines:
        m = _RE_COMPILER.search(line)
        if m is not None:
            compiler_version = m.group("ver")
            break

    program_size = None
    for line in lines:
        m = _RE_PROGRAM_SIZE.match(line)
        if m is None:
            continue
        pairs = {k: int(v) for k, v in _RE_SIZE_PAIR.findall(m.group(1))}
        if not pairs:
            continue
        program_size = {"raw_line": m.group(0).rstrip(), **pairs}
        if all(k in pairs for k in ("Code", "RO-data", "RW-data", "ZI-data")):
            program_size["flash_total"] = (pairs["Code"] + pairs["RO-data"]
                                           + pairs["RW-data"])
            program_size["ram_total"] = pairs["RW-data"] + pairs["ZI-data"]
            program_size["derived_note"] = _FLASH_RAM_NOTE

    diagnostics: list[dict] = []
    for line in lines:
        d = _match_diagnostic_line(line)
        if d is not None:
            diagnostics.append(d)

    if summary is not None:
        error_count = int(summary.group("err"))
        warning_count = int(summary.group("warn"))
        counts_source = "summary_line"
    elif diagnostics:
        error_count = sum(1 for d in diagnostics
                          if d["severity"] in ("error", "fatal error"))
        warning_count = sum(1 for d in diagnostics
                            if d["severity"] == "warning")
        counts_source = "parsed_lines_fallback"
    else:
        error_count = 0
        warning_count = 0
        counts_source = "none"

    return {
        "summary_line_found": summary is not None,
        "axf_name": summary.group("axf") if summary is not None else None,
        "compiler_version": compiler_version,
        "error_count": error_count,
        "warning_count": warning_count,
        "counts_source": counts_source,
        "program_size": program_size,
        "diagnostics": diagnostics,
    }


def _find_section(lines: list[str], title: str) -> int:
    """按章节标题行（整行 strip 后相等）定位 .map 章节起始行，找不到 -1。"""
    for i, line in enumerate(lines):
        if line.strip() == title:
            return i
    return -1


def _parse_component_sizes(lines: list[str], start: int) -> dict:
    """解析 "Image component sizes" 章节（--info sizes 生成的逐对象行）。

    2026-11-29 已用真实 .map（MDK-ARM/linggou(z)/linggou(z).map）核实结构并
    修正截断逻辑：章节内依次为 对象行 → Object Totals → 库成员段（表头 +
    成员行 + Library Totals）→ Grand Totals → ELF Image Totals / ROM Totals。
    旧实现停在首个 Totals 行（Object Totals），漏掉库成员与权威聚合行；现
    totals 取 Grand Totals 行（实测与日志 Program Size 行逐字段一致：Code/
    RO-data/RW-data/ZI-data 四列全等），缺失时回退 Object Totals。库成员行
    计入 rows（Top 列表可能含库成员，如 c_w.l(xxx.o)）。
    """
    rows: list[dict] = []
    object_totals: dict | None = None
    totals: dict | None = None
    for line in lines[start + 1: start + 1 + _MAX_MAP_ROWS]:
        s = line.strip()
        if not s or set(s) <= {"-", "="}:
            continue  # 空行 / 分隔线（--- 与 ==== 均为真实样本核实）：不终止
        if "(incl." in s:
            continue  # (incl. Generated) / (incl. Padding) 备注行（真实样本核实）
        if "code (inc. data)" in s.lower():
            continue  # 列表头（对象段 / 库成员段 / Grand Totals 段各出现一次）
        m = _MAP_ROW_RE.match(line)
        if m is None:
            break  # 非数据、非分隔行 → 章节结束（进入下一章节）
        code, inc_data, ro, rw, zi, dbg = (int(m.group(i)) for i in range(1, 7))
        name = m.group(7)
        if "totals" in name.lower():
            # 聚合行：Grand Totals 为权威口径（实测与 Program Size 一致），其后
            # ELF Image Totals / ROM Totals 不再需要；Object/Library Totals 是
            # 中间聚合，继续扫到 Grand Totals 为止
            entry = {
                "code": code, "ro_data": ro, "rw_data": rw, "zi_data": zi,
                "debug": dbg,
                "flash_total": code + ro + rw,
                "ram_total": rw + zi,
            }
            nl = name.lower()
            if "grand" in nl:
                totals = entry
                break
            if "object" in nl:
                object_totals = entry
            continue
        rows.append({
            "module": name,
            "code": code, "inc_data": inc_data,
            "ro_data": ro, "rw_data": rw, "zi_data": zi,
            "debug": dbg,
            "total": code + ro + rw + zi,
        })
    if totals is None:
        totals = object_totals  # 无 Grand Totals 的截断 map：回退对象聚合行
    return {"source_section": "image_component_sizes", "rows": rows,
            "totals": totals}


def _parse_memory_map(lines: list[str], start: int) -> dict:
    """回退解析 "Memory Map of the image" 章节：Section 行按对象聚合。

    ⚠️ 同样未经真实 .map 样本验证，基于 ARM 链接器标准 map 格式知识实现。
    """
    agg: dict[str, dict] = {}
    order: list[str] = []
    for line in lines[start + 1: start + 1 + _MAX_MAP_ROWS]:
        if line.strip().startswith("Image Symbol Table"):
            break  # 下一章节（"Image Entry point" 等头部信息行在 Section 行之前，不截断）
        m = _MAP_SECTION_RE.match(line)
        if m is None:
            continue
        cls = _SECTION_CLASS.get(m.group(1).lower())
        if cls is None:
            continue  # 未知段名（如调试段）跳过
        obj = m.group(3)
        size = int(m.group(2))
        entry = agg.setdefault(obj, {"module": obj, "code": 0, "ro_data": 0,
                                     "rw_data": 0, "zi_data": 0})
        if obj not in order:
            order.append(obj)
        entry[cls] += size
    rows = []
    for obj in order:
        e = agg[obj]
        e["total"] = e["code"] + e["ro_data"] + e["rw_data"] + e["zi_data"]
        rows.append(e)
    return {"source_section": "memory_map_fallback", "rows": rows,
            "totals": None}


def _parse_map_text(text: str) -> dict:
    """解析链接器 .map：优先 Image component sizes，缺失回退 Memory Map。

    2026-11-29 已用真实 .map（被控工程 MDK-ARM/linggou(z)/linggou(z).map，
    首个真实样本）核实 image_component_sizes 主路径；Memory Map 回退路径
    仍无真实样本，局限如实标注于返回值 note。
    """
    lines = text.splitlines()
    idx = _find_section(lines, "Image component sizes")
    if idx >= 0:
        parsed = _parse_component_sizes(lines, idx)
    else:
        idx2 = _find_section(lines, "Memory Map of the image")
        if idx2 < 0:
            return {"available": False, "error_code": "MAP_SECTION_NOT_FOUND",
                    "reason": "map 内未找到 'Image component sizes' 或 "
                              "'Memory Map of the image' 章节"}
        parsed = _parse_memory_map(lines, idx2)
    rows = parsed["rows"]
    rows.sort(key=lambda r: (-r["total"], r["module"].lower()))
    if parsed["source_section"] == "image_component_sizes":
        note = ("内存占用模块解析已于 2026-11-29 用真实 .map 样本核实"
                "（image_component_sizes 章节；Grand Totals 与日志 Program "
                "Size 行逐字段一致），库成员行计入 Top 排序")
    else:
        note = ("本次走了 'Memory Map of the image' 回退路径——该路径仍未经"
                "真实 .map 样本验证，基于 ARM 链接器标准 map 格式知识实现，"
                "首次拿到此类真实样本后需复核段名聚合口径")
    return {
        "available": True,
        "source_section": parsed["source_section"],
        "modules_total": len(rows),
        "top_modules": rows[:_MAX_MAP_MODULES_TOP],
        "totals": parsed["totals"],
        "note": note,
    }


def _load_and_parse_map(root: Path, profile) -> dict:
    """发现并解析最新 .map；找不到时不中断主结果，返回 available=False。"""
    cands = _discover_build_artifacts(root, profile, ("*.map",))
    if not cands:
        return {"available": False, "error_code": "MAP_NOT_FOUND",
                "reason": "工程根下未发现 .map 文件（Keil 默认产出在 "
                          "Listings/，需在 Options→Listing 勾选生成）"}
    newest = cands[0]
    text, err_code = _read_text_unit(Path(newest["abs_path"]))
    if text is None:
        return {"available": False, "error_code": err_code,
                "reason": f"读取 {newest['rel_path']} 失败"}
    parsed = _parse_map_text(text)
    parsed["map_rel_path"] = newest["rel_path"]
    parsed["map_mtime_iso"] = _iso_mtime(newest["mtime"])
    return parsed


def read_build_log(
    project_root: str,
    log_path: str | None = None,
    parse_map: bool = False,
    profile_path: str | None = None,
) -> dict:
    """解析 Keil 构建日志：错误/警告计数、结构化报错列表、Flash/RAM 占用。

    log_path：可选，相对工程根的日志路径（MDK-ARM/build_verify.log 等）；
    省略时自动发现工程根下 mtime 最新的 build*.log，无匹配再后备
    *.build_log.htm；都找不到返回 LOG_NOT_FOUND（绝不静默返回空结果）。
    parse_map=True 时同时解析最新 .map 的内存占用模块（本工程当前无
    .map 产出时 map.available=False，不影响主结果）。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    拒绝时返回 {"ok": False, "error_code", "reason"}，绝不静默返回空结果。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    if log_path is not None:
        dec = path_guard.check_build_artifact_path(str(root), log_path, profile)
        if not dec.allowed:
            return _err(dec.error_code, dec.reason,
                        log_path=log_path, matched_entry=dec.matched_entry)
        abs_log = Path(dec.abs_path)
        if not abs_log.exists():
            return _err(path_guard.ERROR_FILE_NOT_FOUND,
                        f"文件不存在: {dec.rel_path}", log_path=dec.rel_path)
        if not abs_log.is_file():
            return _err(path_guard.ERROR_NOT_A_FILE,
                        f"该路径是目录不是文件: {dec.rel_path}",
                        log_path=dec.rel_path)
        log_rel = dec.rel_path
        discovered_by = "explicit"
        mtime = abs_log.stat().st_mtime
    else:
        cands = _discover_build_artifacts(root, profile, ("build*.log",))
        source_kind = "auto_build_log"
        if not cands:
            cands = _discover_build_artifacts(root, profile, ("*.build_log.htm",))
            source_kind = "auto_build_log_htm"
        if not cands:
            return _err(
                "LOG_NOT_FOUND",
                "工程根下未发现 build*.log，也未发现 *.build_log.htm 构建日志；"
                "可在 Keil 中重新构建生成日志，或显式传入 log_path"
                "（相对工程根路径）",
            )
        newest = cands[0]
        log_rel = newest["rel_path"]
        abs_log = Path(newest["abs_path"])
        discovered_by = source_kind
        mtime = newest["mtime"]

    text, err_code = _read_text_unit(abs_log)
    if text is None:
        return _err(err_code, f"读取构建日志失败: {log_rel}", log_path=log_rel)
    if abs_log.suffix.lower() in (".htm", ".html"):
        text = _strip_html(text)

    parsed = _parse_build_log_text(text)

    truncated = len(parsed["diagnostics"]) > _MAX_DIAGNOSTICS
    result: dict = {
        "ok": True,
        "project_root": str(root),
        "log_rel_path": log_rel,
        "log_abs_path": str(abs_log),
        "log_mtime_iso": _iso_mtime(mtime),
        "discovered_by": discovered_by,
        "parse_map": parse_map,
        "compiler_version": parsed["compiler_version"],
        "summary_line_found": parsed["summary_line_found"],
        "axf_name": parsed["axf_name"],
        "error_count": parsed["error_count"],
        "warning_count": parsed["warning_count"],
        "counts_source": parsed["counts_source"],
        "program_size": parsed["program_size"],
        "diagnostics": parsed["diagnostics"][:_MAX_DIAGNOSTICS],
        "diagnostics_truncated": truncated,
        "verification_notes": [
            "诊断行四种格式（AC6 armclang、AC5 armcc、armasm、armlink）已于 "
            "2026-11-28 用本机 Arm Compiler 6.24 实测核实（与被控工程日志顶部 "
            "'Using Compiler V6.24' 同版本；各编译器触发真实错误样本）",
            "error/warning 总数取自日志结尾 '\"*.axf\" - N Error(s), M Warning(s).'"
            "汇总行（经真实日志验证）；无汇总行时回退逐条诊断计数"
            "（counts_source=parsed_lines_fallback）",
            "Program Size 行字段解析经被控工程 5 份真实构建日志验证",
        ],
    }
    if truncated:
        result["diagnostics_note"] = (
            f"结构化报错超过 {_MAX_DIAGNOSTICS} 条已截断；完整计数以 "
            f"error_count/warning_count（汇总行）为准")
    if parse_map:
        result["map"] = _load_and_parse_map(root, profile)
    return result


# --------------------------------------------------------------------------
# 工具 10：check_static_rules
# --------------------------------------------------------------------------

def _select_rule_modules(mods: list, rule_ids: list[str] | None):
    """按 rule_ids 过滤规则模块；匹配规则：先按 RULE_META.rule_id 精确
    比较，再按模块名比较（均大小写不敏感）。返回 (selected, unknown)。"""
    if not rule_ids:
        return list(mods), []
    selected: list = []
    unknown: list[str] = []
    for raw in rule_ids:
        key = str(raw).strip().lower()
        if not key:
            continue
        hit = next(
            (t for t in mods
             if t[1].RULE_META["rule_id"].lower() == key
             or t[0].lower() == key),
            None,
        )
        if hit is not None:
            if hit not in selected:
                selected.append(hit)
        else:
            unknown.append(str(raw))
    return selected, unknown


def check_static_rules(
    project_root: str,
    target_paths: list[str] | None = None,
    rule_ids: list[str] | None = None,
    profile_path: str | None = None,
) -> dict:
    """对默认/指定范围的源码执行静态规则，返回带去重指纹的 Finding 列表。

    target_paths：可选。默认范围 = get_symbol 的默认 scope
    （active_build_and_writable_dirs：生效 Target 编译清单 ∪ writable/
    guarded 目录源文件，黑名单硬拦截）；显式传入时为相对路径列表
    （目录或文件），逐条仍受 path_guard 校验。
    rule_ids：可选，只跑指定规则（按 RULE_META.rule_id 或模块名，
    大小写不敏感；未识别的记入 unknown_rule_ids，不静默忽略）。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    拒绝时返回 {"ok": False, "error_code", "reason"}，绝不静默返回空结果。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    skipped: list[dict] = []
    scope_issues: list[str] = []
    scope_entries: list[str] = []
    breakdown: dict = {}

    if target_paths is None:
        # 默认范围：复用 get_symbol 的默认 scope 构建逻辑（不重新发明）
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
        scope_mode = "active_build_and_writable_dirs"
    else:
        scope_mode = "custom"
        for item in target_paths:
            if not isinstance(item, str) or not item.strip():
                return _err("INVALID_TARGET_PATHS",
                            f"target_paths 条目必须是非空字符串，收到 {item!r}")
        try:
            files, skipped, scope_issues, scope_entries = \
                _build_custom_scope_files(root, profile, target_paths)
        except path_guard.PathRejected as e:
            return _err(e.error_code, f"target_paths 条目非法: {e.reason}",
                        matched_entry=e.matched_entry)

    # 引擎统一读文件（规则不做任何文件 IO）；编码探测与 get_symbol 同款
    units: list[SourceUnit] = []
    read_failures: list[dict] = []
    for rel in files:
        abs_p = root / rel.replace("/", os.sep)
        try:
            raw = abs_p.read_bytes()
        except OSError as e:
            read_failures.append({"rel_path": rel,
                                  "error_code": "FILE_READ_FAILED",
                                  "reason": str(e)})
            continue
        enc = detect_encoding(raw)
        if enc == "binary":
            read_failures.append({"rel_path": rel,
                                  "error_code": "BINARY_FILE_SKIPPED",
                                  "reason": "探测为二进制文件，不参与规则扫描"})
            continue
        units.append(SourceUnit(rel_path=rel, lines=split_source_lines(decode_with(raw, enc))))

    # 规则发现与调度（单条规则损坏不影响其余规则）
    mods, load_errors = load_rule_modules()
    selected, unknown = _select_rule_modules(mods, rule_ids)
    ctx = RuleContext(project_root=root, files=units)
    findings = []
    rule_errors: list[str] = []
    rules_run: list[dict] = []
    for mod_name, mod in selected:
        meta = mod.RULE_META
        rules_run.append({"rule_id": meta["rule_id"], "module": mod_name,
                          "severity": meta["severity"],
                          "description": meta.get("description", "")})
        try:
            mod_findings = mod.run(ctx)
        except Exception as e:  # noqa: BLE001——单条规则运行失败不拖垮整体
            rule_errors.append(f"{mod_name}: 运行失败 {e!r}")
            continue
        findings.extend(mod_findings)

    # 按指纹去重 + 确定性排序（rule_id, rel_path, line）+ 上限截断
    seen_fp: set[str] = set()
    deduped: list = []
    for f in findings:
        if f.fingerprint in seen_fp:
            continue
        seen_fp.add(f.fingerprint)
        deduped.append(f)
    deduped.sort(key=lambda f: (f.rule_id, f.rel_path.lower(), f.line))
    truncated = len(deduped) > MAX_FINDINGS

    result: dict = {
        "ok": True,
        "project_root": str(root),
        "scope_mode": scope_mode,
        "scope_entries": scope_entries,
        "files_scanned": len(units),
        "rules_requested": rule_ids,
        "rules_run": rules_run,
        "unknown_rule_ids": unknown,
        "rule_load_errors": load_errors,
        "rule_runtime_errors": rule_errors,
        "findings": [f.to_dict() for f in deduped[:MAX_FINDINGS]],
        "findings_truncated": truncated,
        "skipped_files": (skipped + read_failures)[:_SKIPPED_LIMIT],
        "note": "规则为正则/文本启发式（非完整 C 语法分析），命中仅代表"
                "高风险模式，需人工复核；fingerprint = sha1(rule_id|rel_path"
                "|line)[:12]，用于复核与消融统计去重",
    }
    if breakdown:
        result["scope_breakdown"] = breakdown
    if scope_issues:
        result["scope_issues"] = scope_issues
    if len(skipped) + len(read_failures) > _SKIPPED_LIMIT:
        result["skipped_truncated"] = True
    return result


# --------------------------------------------------------------------------
# 工具 15（M2 首个）：run_keil_build —— 触发真实 UV4.exe 构建并解析产物日志
# --------------------------------------------------------------------------

# 构建调用默认超时（秒）。2026-11-29 本机实测：56 源文件全量重编约 5 秒、
# 增量约 1 秒；120 秒给慢机器 / 更大工程留足余量，调用方可用 timeout_sec 覆盖。
_DEFAULT_BUILD_TIMEOUT_SEC = 120

_RUN_KEIL_BUILD_NOTES = (
    "退出码/弹窗/耗时三件套为 2026-11-29 本机 linggou(z) 实测：构建成功 "
    "exit_code=0（全量 56 源文件约 5 秒、增量约 1 秒），UV4 主界面自动关闭"
    "无需任何人工点击；非 0 退出码为 Keil 文档定义的警告/错误分级（本工具"
    "只透传不翻译，未逐级实测）",
    "elapsed_seconds 为 Python perf_counter 实测（UV4 启动→退出），可与"
    "日志内 Keil 自述的 Build Time Elapsed 交叉验证",
    "本工具单次调用不自动重试（retries_used 恒为 0）；方案文档'写码→编译→"
    "修错'闭环的 max_retries=3 属上层多智能体循环职责，不在本工具内",
    "本工具只触发构建与生成时间戳日志（绝不覆盖已有文件），不读写任何"
    "源码/.uvprojx/.ioc/.yaml 文件内容",
)


def _pick_build_log_name(log_dir: Path, now: datetime) -> str:
    """生成不与已有文件冲突的时间戳日志名：build_YYYYMMDD_HHMMSS.log。

    同一秒内第二次构建追加 _2、_3……——绝不覆盖任何已有文件（被控工程
    MDK-ARM/ 下有 build_verify.log 等历史日志，均不可触碰）。
    """
    base = now.strftime("build_%Y%m%d_%H%M%S")
    name = f"{base}.log"
    k = 1
    while (log_dir / name).exists():
        k += 1
        name = f"{base}_{k}.log"
    return name


def run_keil_build(
    project_root: str,
    target: str | None = None,
    timeout_sec: float | int = _DEFAULT_BUILD_TIMEOUT_SEC,
    profile_path: str | None = None,
) -> dict:
    """触发一次真实 Keil 构建（UV4.exe -b）并返回结构化构建结果。

    ⚠️ 本项目第一个有真实副作用的工具：会在真实工程上刷新编译产物
    （.axf/.hex/Objects/*.o/.map）并在 .uvprojx 同目录（被控工程即
    MDK-ARM/）新增一个带时间戳的构建日志。不修改任何源码/.uvprojx/
    .ioc/.yaml 内容（工具实现里没有对它们的任何写逻辑，日志由 UV4.exe
    自行经 -o 参数生成，本工具不经手文件写入）。

    前置配置：profile 的 project.keil_uv4_path 必须配置本机 UV4.exe 绝对
    路径（不做自动探测、绝不硬编码兜底）；未配置返回 UV4_PATH_NOT_CONFIGURED。

    参数：
      project_root  工程根目录（与其余工具一致）。
      target        可选，构建 Target 名；省略取 profile.active_target。
      timeout_sec   可选，构建超时秒数（默认 120；超时返回结构化
                    BUILD_TIMEOUT，绝不抛异常炸穿 dispatch）。
      profile_path  可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。

    返回（ok=True 时）：exit_code（UV4 真实退出码）、log_path（相对工程根）、
    elapsed_seconds（Python 侧实测调用耗时）、retries_used（恒 0，单次调用
    不自动重试），以及复用 read_build_log 解析的 error_count / warning_count /
    program_size / diagnostics 构建摘要。ok 的语义：仅代表调用链路完整
    （UV4 启动→退出→日志生成→解析成功）；构建本身的成败看 exit_code 与
    error_count——编译报错是正常返回结果，不是工具错误。

    失败时统一 {"ok": False, "error_code", "reason"}，错误码：
      PROFILE_MISSING / PROFILE_INVALID / ROOT_DIR_MISMATCH（复用 profile 校验）
      INVALID_TIMEOUT_SEC / INVALID_TARGET        参数非法
      UV4_PATH_NOT_CONFIGURED / UV4_EXE_NOT_FOUND UV4.exe 未配置 / 路径不存在
      UVPROJX_NOT_FOUND                           工程文件不存在
      BUILD_TIMEOUT / UV4_START_FAILED            构建超时 / 进程启动失败
      BUILD_LOG_MISSING / BUILD_LOG_PARSE_FAILED  UV4 退出但无日志 / 日志解析失败
    （path_guard 拒绝生成的日志路径时透传其 error_code。）
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    # timeout_sec 校验（bool 是 int 子类须显式排除；NaN/inf 一并防御）
    if (isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(timeout_sec) or timeout_sec <= 0):
        return _err("INVALID_TIMEOUT_SEC",
                    f"timeout_sec 必须是正数（秒），收到 {timeout_sec!r}")

    # UV4.exe 路径：profile 可选字段 project.keil_uv4_path（机器相关绝对路径，
    # 与 svd_path 同风格；不做自动探测——未配置就明确报错，绝不硬编码兜底）
    uv4 = profile.keil_uv4_path
    if not uv4:
        return _err(
            "UV4_PATH_NOT_CONFIGURED",
            "配置缺少 project.keil_uv4_path 字段（UV4.exe 绝对路径，本工具唯一"
            "的外部可执行文件来源）；请在 .stm32_copilot.yaml 的 project 段补充"
            '后重试，例如 keil_uv4_path: "C:/Keil_v5/UV4/UV4.exe"',
        )
    if not Path(uv4).is_file():
        return _err("UV4_EXE_NOT_FOUND",
                    f"project.keil_uv4_path 指向的 UV4.exe 不存在: {uv4!r}")

    # 画像 uvprojx_path 越界校验（防御纵深，2026-11-29 补）：profile.uvprojx_path
    # 来自配置文件，若被误配为绝对路径或含 ".." 的值，未校验直接 `root / ...`
    # 可越出工程根；复用 register_keil_source 同款 normalize_rel_path +
    # resolve_inside_root 双保险（只做路径合法性判定，不触发任何写路径授权
    # 语义——run_keil_build 只读 .uvprojx 传给 UV4，不写它）。
    try:
        uvprojx_rel_norm = path_guard.normalize_rel_path(profile.uvprojx_path)
        uvprojx_abs = path_guard.resolve_inside_root(str(root), uvprojx_rel_norm)
    except path_guard.PathRejected as e:
        return _err(
            "UVPROJX_PATH_INVALID",
            f"project.uvprojx_path 配置非法或越出工程根（{e.reason}）: "
            f"{profile.uvprojx_path!r}")
    if not uvprojx_abs.is_file():
        return _err("UVPROJX_NOT_FOUND",
                    f"profile.uvprojx_path 指向的工程文件不存在: "
                    f"{profile.uvprojx_path!r}")

    # Target：显式参数优先，缺省取 profile.active_target
    target_used = target if target is not None else profile.active_target
    if not isinstance(target_used, str) or not target_used.strip():
        return _err("INVALID_TARGET",
                    f"target 必须是非空字符串（或省略以取 profile.active_target），"
                    f"收到 {target_used!r}")

    # 日志文件：与 .uvprojx 同目录（被控工程即 MDK-ARM/），时间戳命名防覆盖
    log_dir = uvprojx_abs.parent
    log_name = _pick_build_log_name(log_dir, datetime.now())
    log_rel = os.path.relpath(str(log_dir / log_name), str(root)).replace("\\", "/")

    # 生成路径防御性过产物路径校验（与 read_build_log 的读取口径一致）：
    # 自定义黑名单若恰好覆盖生成名，先拦在调用前而不是构建后
    dec = path_guard.check_build_artifact_path(str(root), log_rel, profile)
    if not dec.allowed:
        return _err(dec.error_code,
                    f"生成的日志路径被 path_guard 拒绝（请检查 write_policy."
                    f"readonly_blacklist 配置）: {dec.reason}",
                    log_path=log_rel, matched_entry=dec.matched_entry)
    log_abs = dec.abs_path

    # 列表参数 + shell=False：能正确等待 GUI 子进程并拿到真实退出码；路径含
    # 括号/空格/中文（"linggou(z)901轻量化"）时只有这种方式可靠（2026-11-29 实测）
    cmd = [uv4, "-b", str(uvprojx_abs), "-t", target_used, "-o", log_abs]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, shell=False, capture_output=True,
                              timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return _err(
            "BUILD_TIMEOUT",
            f"UV4.exe 构建超过 {timeout_sec} 秒被终止；真实工程全量重编约 5 秒、"
            "增量约 1 秒（2026-11-29 实测），持续超时请检查工程状态或调大 "
            "timeout_sec 后重试",
            log_path=log_rel, elapsed_seconds=round(elapsed, 3), retries_used=0)
    except OSError as e:
        elapsed = time.perf_counter() - t0
        return _err("UV4_START_FAILED", f"UV4.exe 进程启动失败: {e}",
                    log_path=log_rel, elapsed_seconds=round(elapsed, 3),
                    retries_used=0)
    elapsed = time.perf_counter() - t0

    if not Path(log_abs).is_file():
        return _err("BUILD_LOG_MISSING",
                    f"UV4.exe 已退出（exit_code={proc.returncode}）但未生成日志 "
                    f"{log_rel}；请检查 UV4 版本与参数兼容性",
                    exit_code=proc.returncode, log_path=log_rel,
                    elapsed_seconds=round(elapsed, 3), retries_used=0)

    # 复用 read_build_log 全量解析（不重写日志解析逻辑）；profile_path 原样透传
    parsed = read_build_log(str(root), log_path=log_rel, parse_map=False,
                            profile_path=profile_path)
    if not parsed.get("ok"):
        return _err("BUILD_LOG_PARSE_FAILED",
                    f"构建已执行（exit_code={proc.returncode}）但日志解析失败: "
                    f"{parsed.get('reason')}",
                    exit_code=proc.returncode, log_path=log_rel,
                    elapsed_seconds=round(elapsed, 3), retries_used=0,
                    parse_detail=parsed)

    return {
        # ok 语义：调用链路完整（启动→退出→日志生成→解析成功）；构建成败看
        # exit_code 与 error_count——编译报错是正常返回结果，不是工具错误
        "ok": True,
        "project_root": str(root),
        "target": target_used,
        "exit_code": proc.returncode,
        "log_path": log_rel,
        "log_abs_path": str(Path(log_abs)),
        "elapsed_seconds": round(elapsed, 3),
        "retries_used": 0,  # 单次调用不自动重试；max_retries=3 属上层闭环职责
        "error_count": parsed["error_count"],
        "warning_count": parsed["warning_count"],
        "program_size": parsed["program_size"],
        "diagnostics": parsed["diagnostics"],
        "diagnostics_truncated": parsed["diagnostics_truncated"],
        "summary_line_found": parsed["summary_line_found"],
        "counts_source": parsed["counts_source"],
        "compiler_version": parsed["compiler_version"],
        "verification_notes": list(_RUN_KEIL_BUILD_NOTES),
    }


READ_BUILD_LOG_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "log_path": {
            "type": "string",
            "description": "可选：相对工程根的日志路径（如 MDK-ARM/build_verify.log）；"
                           "省略时自动发现 mtime 最新的 build*.log，后备 *.build_log.htm",
        },
        "parse_map": {
            "type": "boolean", "default": False,
            "description": "是否同时解析最新 .map 的内存占用模块（Top 模块 + 总量）",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root"],
}

READ_BUILD_LOG_DESCRIPTION = (
    "解析 Keil 构建日志：error/warning 计数（取自汇总行）、结构化报错列表"
    "（file/line/col/severity/code/message，四种诊断格式——AC6 armclang、"
    "AC5 armcc、armasm、armlink——均经本机编译器实测核实）、Program Size 的 "
    "Flash/RAM 统计（Code/RO-data/RW-data/ZI-data + 推导总量）。日志自动发现"
    "（build*.log 按 mtime 最新，后备 *.build_log.htm），路径经 path_guard "
    "构建产物变体校验。parse_map=True 时解析 .map 的 Top 内存占用模块"
    "（.map 解析未经真实样本验证，结果中如实标注）。"
)

CHECK_STATIC_RULES_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "target_paths": {
            "type": "array", "items": {"type": "string"},
            "description": "可选：相对路径列表（目录或文件）限定扫描范围；"
                           "默认 = 生效 Target 编译清单 ∪ writable/guarded 目录源文件"
                           "（与 get_symbol 默认 scope 一致，黑名单硬拦截）",
        },
        "rule_ids": {
            "type": "array", "items": {"type": "string"},
            "description": "可选：只跑指定规则（按规则 rule_id 或模块名，"
                           "大小写不敏感）；未识别的记入 unknown_rule_ids",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root"],
}

CHECK_STATIC_RULES_DESCRIPTION = (
    "对默认/指定范围的源码执行嵌入式静态规则，返回命中列表（rule_id、"
    "severity、精确 file:line、代码片段、去重指纹）。初始规则：isr_blocking"
    "（中断服务函数内调用 HAL_Delay/osDelay 等阻塞 API）、volatile_check"
    "（ISR 写入的全局变量声明缺 volatile）。规则为插件式（mcp_server/rules/ "
    "下新增模块即自动被发现），启发式检测需人工复核。"
)

RUN_KEIL_BUILD_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "target": {
            "type": "string",
            "description": "可选：构建 Target 名；省略时取 profile.active_target",
        },
        "timeout_sec": {
            "type": "number", "default": 120,
            "description": "构建超时秒数（超时返回结构化错误 BUILD_TIMEOUT，不抛异常）",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root"],
}

RUN_KEIL_BUILD_DESCRIPTION = (
    "触发一次真实 Keil 构建（UV4.exe -b，M2 首个有真实副作用的工具）并返回"
    "结构化结果：exit_code（UV4 真实退出码）、error/warning 计数、Program Size "
    "的 Flash/RAM 统计、结构化诊断列表（复用 read_build_log 解析）、Python 侧"
    "实测 elapsed_seconds。单次调用不自动重试（retries_used 恒 0，重试属上层"
    "'写码→编译→修错'闭环）。前置配置：profile 的 project.keil_uv4_path 必须"
    "是本机 UV4.exe 绝对路径（未配置返回 UV4_PATH_NOT_CONFIGURED，不做自动"
    "探测、绝不硬编码兜底）。副作用仅限构建产物刷新与 .uvprojx 同目录新增"
    "时间戳日志（绝不覆盖已有文件），不触碰任何源码/.uvprojx/.ioc/.yaml 内容。"
    "ok=True 仅代表调用链路完整，构建成败看 exit_code 与 error_count。"
)
