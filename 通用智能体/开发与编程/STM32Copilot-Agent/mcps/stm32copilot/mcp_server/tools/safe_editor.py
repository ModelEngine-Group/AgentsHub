# -*- coding: utf-8 -*-
"""工具 11：plan_source_edit / apply_source_edit / rollback_source_edit（事务型安全编辑器）。

本组是 M1 全部 12 个工具中唯一真正写盘的工具组，模块级红线（与交接要求逐条对应）：
- plan_source_edit 纯只读内存计算，绝不写任何文件，可在真实工程上安全调用；
- apply_source_edit 是本组唯一的写盘入口，且"先 plan 后 apply"在代码结构上
  强制：apply 只接受 plan_source_edit 输出的 plan_id（内部携带工程根、目标
  路径、基线哈希等），没有任何"直接传 rel_path 绕过 plan 写盘"的后门；
- 同一 plan 只能成功 apply 一次：成功后标记 consumed（保留记录以便对重复
  apply 报 PLAN_ALREADY_APPLIED），失败不消费（文件若恢复到基线状态可重试）；
- apply 前强制二次校验目标文件 SHA-256 与 plan 生成时一致，防止静默覆盖
  并发修改；备份先于写入，且备份写入后逐字节校验通过才允许动目标文件；
- 写入保持原编码与原换行习惯：未编辑行逐字节保留原终结符（MIXED 混排
  不被统一），编辑区按文件主导换行符展开；编码沿用探测结果（GBK 文件仍写
  GBK），新内容含原编码无法表示的字符时整体拒绝，绝不静默转 UTF-8；
- 备份一律落在被编辑工程根的 .ai_backup/{timestamp}_{plan_id}/ 下，按原
  相对路径结构存放（备份 Core/Src/gpio.c → .ai_backup/{ts}_{plan_id}/Core/
  Src/gpio.c），目录随工程走、回滚自包含。.ai_backup 已加入 path_guard 系统
  黑名单，对全部工具不可读、不可写（备份不作为任何工具的数据源）。

计划表与快照登记表均为进程内内存字典（模块级），MCP 服务进程重启即丢失：
- plan 丢失 → apply 返回 PLAN_NOT_FOUND，需重新 plan（可接受的设计，接口
  规范明确不要求持久化到磁盘数据库）；
- 快照登记丢失 → rollback 返回 SNAPSHOT_NOT_FOUND，但备份目录仍在工程根
  .ai_backup/ 下，可人工恢复（错误信息与返回值中均提示）。

状态流（规范第五章，五步顺序不可调换）：
  1. 路径安全检查（path_guard.normalize_rel_path + resolve_inside_root）
  2. 黑名单检查（check_read_path 内系统黑名单 ∪ 配置黑名单硬拦截）
  3. 白名单/保护区判定（check_write_path → FULL_WRITE / USER_CODE_ONLY）
  4. 块边界校验（仅 modify 且 USER_CODE_ONLY：每处 edit 必须完整落在某一对
     配对的 "/* USER CODE BEGIN X */"/"/* USER CODE END X */" 内部——标记
     行本身不可编辑；任一处越界即整体拒绝 OUTSIDE_USER_CODE_BLOCK）
  5. 生成 Plan（base_sha256 + unified_diff，暂存内存，等待下一轮显式确认）
"""

from __future__ import annotations

import difflib
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path, PureWindowsPath

from ..core import path_guard
from ..core.encoding_utils import (
    decode_with,
    detect_encoding,
    detect_newline,
    sha256_bytes,
    split_source_lines,
)
from .project_read import _load_profile_or_error

# ---- 错误码 ----
ERROR_OUTSIDE_USER_CODE_BLOCK = "OUTSIDE_USER_CODE_BLOCK"  # 编辑越出 USER CODE 块
ERROR_FILE_ALREADY_EXISTS = "FILE_ALREADY_EXISTS"          # create 目标已存在
ERROR_INVALID_OPERATION = "INVALID_OPERATION"              # operation 非法
ERROR_INVALID_EDITS = "INVALID_EDITS"                      # edits 结构/区间非法
ERROR_UNSUPPORTED_ENCODING = "UNSUPPORTED_ENCODING"        # 目标探测为 binary
ERROR_PLAN_NOT_FOUND = "PLAN_NOT_FOUND"                    # plan_id 不在内存表
ERROR_PLAN_EXPIRED = "PLAN_EXPIRED"                        # plan 超时未 apply
ERROR_PLAN_ALREADY_APPLIED = "PLAN_ALREADY_APPLIED"        # 同一 plan 重复 apply
ERROR_USER_CONFIRMATION_REQUIRED = "USER_CONFIRMATION_REQUIRED"  # 未显式确认
ERROR_CONCURRENT_MODIFICATION = "CONCURRENT_MODIFICATION"  # plan 后文件被改
ERROR_BACKUP_FAILED = "BACKUP_FAILED"                      # 备份失败（未触目标）
ERROR_WRITE_FAILED = "WRITE_FAILED"                        # 写目标失败（备份已留）
ERROR_SNAPSHOT_NOT_FOUND = "SNAPSHOT_NOT_FOUND"            # 快照登记表无此 id
ERROR_BACKUP_FILE_MISSING = "BACKUP_FILE_MISSING"          # 登记在而备份文件丢
ERROR_RESTORE_FAILED = "RESTORE_FAILED"                    # 回滚写回失败
ERROR_ENCODING_NOT_REPRESENTABLE = "ENCODING_NOT_REPRESENTABLE"  # 原编码装不下新内容

# ---- 内存登记表（MCP 服务进程内；重启即清空，属可接受设计，见模块 docstring）----
_PLAN_STORE: dict[str, dict] = {}
_SNAPSHOT_STORE: dict[str, dict] = {}
_STORE_LOCK = threading.Lock()
_PLAN_TTL_SECONDS = 24 * 3600   # plan 生成后 24h 内未 apply 即过期
_MAX_PLANS = 256                # 防长期运行进程内存无限增长，超出淘汰最旧
_MAX_SNAPSHOTS = 256
_MAX_EDITS_PER_PLAN = 200       # 单 plan 编辑条数上限（异常输入保护）

# USER CODE 标记：X 允许为空、数字或 Header/Includes 等标识符（真实 CubeMX 格式）
_RE_BEGIN = re.compile(r"/\*\s*USER CODE BEGIN\s*([^\s*]*?)\s*\*/")
_RE_END = re.compile(r"\s*/\*\s*USER CODE END\s*([^\s*]*?)\s*\*/")
# 与 encoding_utils 同口径的换行切分（仅 \r\n|\r|\n，不用 splitlines 全集）
_NEWLINE_TOKEN_RE = re.compile(r"\r\n|\r|\n")


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "allowed": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


# --------------------------------------------------------------------------
# 换行保真：带终结符切分 / 主导换行符 / 行区间拼接
# --------------------------------------------------------------------------

def _split_with_terminators(text: str) -> tuple[list[str], list[str]]:
    """切分为行列表，并给每行记录它原有的换行终结符（未编辑行逐字节保留）。

    返回 (lines, terms)：terms[i] 是第 i+1 行的终结符（"\\r\\n" / "\\n" / "\\r"），
    末行无换行时对应项为 ""。与 split_source_lines 同口径（仅按真实换行切分，
    行号与编辑器一致）。
    """
    lines = split_source_lines(text)
    terms = _NEWLINE_TOKEN_RE.findall(text)
    while len(terms) < len(lines):
        terms.append("")
    return lines, terms[: len(lines)]


def _dominant_newline(terms: list[str]) -> str:
    """取被替换区间将使用的主导换行符（编辑区沿用文件自己的换行习惯）。

    统计各终结符出现次数取最多；并列时偏向 CRLF（Keil/Windows 工程默认）；
    文件无任何换行符时用 CRLF 并在 plan 结果的 newline 字段说明。
    """
    counts = {"\r\n": 0, "\n": 0, "\r": 0}
    for t in terms:
        if t in counts:
            counts[t] += 1
    best = max(counts.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "\r\n"


def _splice_edits(
    lines: list[str], terms: list[str], edits: list[dict], join_nl: str
) -> str:
    """按升序不重叠的 edits 把行区间替换进原文，返回新文本（纯内存）。

    保真规则：
    - 未编辑行：text 与终结符均逐字节保留（MIXED 混排不被统一）；
    - 编辑区新增的中间行：用文件主导换行符 join_nl 连接；
    - 编辑区最后一行：继承被替换区间末行的原终结符——文件"是否以换行结尾"
      的习惯不被静默改变；
    - 删除区间（new_text 为空串）连终结符一并移除，等同编辑器删除语义。
    """
    out: list[tuple[str, str]] = []
    pos = 0  # 0 起始，指向 lines 中下一个未处理的行
    for e in edits:
        s0 = e["start_line"] - 1
        e0 = e["end_line"] - 1
        out.extend((lines[i], terms[i]) for i in range(pos, s0))
        seg_term = terms[e0]  # 被替换区间末行的原终结符
        new_lines = split_source_lines(e["new_text"])
        if new_lines:
            for nl in new_lines[:-1]:
                out.append((nl, join_nl))
            out.append((new_lines[-1], seg_term))
        pos = e0 + 1
    out.extend((lines[i], terms[i]) for i in range(pos, len(lines)))
    return "".join(t + term for t, term in out)


# --------------------------------------------------------------------------
# USER CODE 块解析与边界校验（第 4 步，本工具组独有）
# --------------------------------------------------------------------------

def _parse_user_code_blocks(lines: list[str]) -> tuple[list[dict], list[dict]]:
    """扫描行列表，配对 BEGIN/END 标记，返回 (blocks, malformed)。

    block = {id, begin_line, end_line}；可编辑内部区间为
    [begin_line+1, end_line-1]——标记行本身属于保护机制，不允许编辑。
    同一行同时含 BEGIN 与 END 的畸形情况按先 BEGIN 后 END 处理；
    未配对标记记入 malformed 作告警，不参与边界判定。
    """
    blocks: list[dict] = []
    malformed: list[dict] = []
    stack: list[list] = []  # [id, begin_line]
    for i, ln in enumerate(lines, start=1):
        mb = _RE_BEGIN.search(ln)
        if mb:
            stack.append([mb.group(1), i])
        me = _RE_END.search(ln)
        if me:
            for j in range(len(stack) - 1, -1, -1):
                if stack[j][0] == me.group(1):
                    blocks.append(
                        {"id": stack[j][0], "begin_line": stack[j][1], "end_line": i})
                    for k in range(j + 1, len(stack)):
                        malformed.append({"id": stack[k][0],
                                          "begin_line": stack[k][1],
                                          "reason": "BEGIN 未配对即被后续 END 覆盖"})
                    del stack[j:]
                    break
            else:
                malformed.append({"id": me.group(1), "line": i,
                                  "reason": "END 无对应 BEGIN"})
    for sid, bl in stack:
        malformed.append({"id": sid, "begin_line": bl, "reason": "BEGIN 无对应 END"})
    return blocks, malformed


def _blocks_view(blocks: list[dict]) -> list[dict]:
    """对外展示用的块清单（含可编辑内部区间）。"""
    return [
        {
            "id": b["id"],
            "begin_line": b["begin_line"],
            "end_line": b["end_line"],
            "interior_range": [b["begin_line"] + 1, b["end_line"] - 1],
        }
        for b in blocks
    ]


def _nearest_block_hint(blocks: list[dict], start: int, end: int) -> dict | None:
    """给出距越界区间最近的合法块提示（区间重叠距离记 0）。"""
    best = None
    best_gap = None
    for b in blocks:
        ib, ie = b["begin_line"] + 1, b["end_line"] - 1
        gap = max(ib - end, start - ie, 0)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = b
    if best is None:
        return None
    return {"id": best["id"],
            "interior_range": [best["begin_line"] + 1, best["end_line"] - 1],
            "line_distance": best_gap}


def _check_block_containment(
    blocks: list[dict], edits: list[dict]
) -> dict | None:
    """逐条检查 edit 是否完整落在某一对配对块的内部；返回第一个违规详情。

    违规判定：不存在任何块使 edit.start >= 块内部起点 且 edit.end <= 块内部
    终点。跨块（从块 0 尾部跨到块 1 头部）、压线改标记行、块外生成代码区
    一律违规——哪怕只超出 1 行也整体拒绝。
    """
    for idx, e in enumerate(edits):
        s, t = e["start_line"], e["end_line"]
        ok = False
        for b in blocks:
            ib, ie = b["begin_line"] + 1, b["end_line"] - 1
            if ib <= ie and s >= ib and t <= ie:
                ok = True
                break
        if not ok:
            return {
                "edit_index": idx,
                "start_line": s,
                "end_line": t,
                "nearest_block": _nearest_block_hint(blocks, s, t),
                "available_blocks": _blocks_view(blocks),
            }
    return None


# --------------------------------------------------------------------------
# edits 归一化与 Keil 挂接提示
# --------------------------------------------------------------------------

def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _normalize_edits(operation: str, edits) -> tuple[list[dict] | str, dict | None]:
    """校验并归一化 edits。modify → 升序不重叠的 dict 列表；create → 内容串。

    返回 (normalized, err)；err 非 None 表示参数非法（已含错误码与原因）。
    """
    if operation == "create":
        if not isinstance(edits, str):
            return None, _err(
                ERROR_INVALID_EDITS,
                "operation=create 时 edits 必须是完整新文件内容的字符串，"
                f"收到 {type(edits).__name__}")
        return edits, None
    # modify：行区间替换列表
    if not isinstance(edits, list) or not edits:
        return None, _err(
            ERROR_INVALID_EDITS,
            "operation=modify 时 edits 必须是非空列表，每条形如 "
            '{"start_line": int, "end_line": int, "new_text": str}')
    if len(edits) > _MAX_EDITS_PER_PLAN:
        return None, _err(ERROR_INVALID_EDITS,
                          f"单次 plan 的 edits 条数超过上限 {_MAX_EDITS_PER_PLAN}")
    norm: list[dict] = []
    for i, e in enumerate(edits):
        if not isinstance(e, dict):
            return None, _err(ERROR_INVALID_EDITS,
                              f"edits[{i}] 必须是对象，收到 {type(e).__name__}")
        s, t, nt = e.get("start_line"), e.get("end_line"), e.get("new_text")
        if not _is_int(s) or not _is_int(t):
            return None, _err(ERROR_INVALID_EDITS,
                              f"edits[{i}] 的 start_line/end_line 必须是整数，"
                              f"收到 {s!r}/{t!r}")
        if s < 1 or t < s:
            return None, _err(
                ERROR_INVALID_EDITS,
                f"edits[{i}] 行区间非法：要求 1 <= start_line <= end_line，"
                f"收到 [{s}, {t}]")
        if not isinstance(nt, str):
            return None, _err(ERROR_INVALID_EDITS,
                              f"edits[{i}] 的 new_text 必须是字符串（删除内容可传"
                              f"空串），收到 {type(nt).__name__}")
        norm.append({"start_line": s, "end_line": t, "new_text": nt})
    norm.sort(key=lambda x: (x["start_line"], x["end_line"]))
    for a, b in zip(norm, norm[1:]):
        if b["start_line"] <= a["end_line"]:
            return None, _err(
                ERROR_INVALID_EDITS,
                f"edits 行区间重叠：[{a['start_line']}, {a['end_line']}] 与 "
                f"[{b['start_line']}, {b['end_line']}]（区间必须互不重叠，"
                "多行追加请合并到一条 edit 的 new_text 中）")
    return norm, None


def _build_keil_sync_todo(rel_norm: str, new_directory: bool) -> list[str] | None:
    """新建 .c/.h 文件或新目录时给出 2 步 Keil 手动挂接提示；已有文件修改不需要。"""
    suffix = PureWindowsPath(rel_norm).suffix.lower()
    if suffix in (".c", ".cpp", ".cxx", ".cc"):
        steps = [
            f"步骤1/2：在 Keil 中右键目标分组 → Add Existing Files to Group → "
            f"挂接 {rel_norm}；未挂接的 .c 不会参与编译",
            "步骤2/2：若同时新建了配套 .h，确认其所在目录已在 Include Path 中"
            "（Options for Target → C/C++ → Include Paths）",
        ]
    elif suffix in (".h", ".hpp", ".inc"):
        steps = [
            f"步骤1/2：确认新头文件所在目录已加入 Include Path（Options for "
            f"Target → C/C++ → Include Paths），否则其他文件 #include 找不到 {rel_norm}",
            "步骤2/2：头文件无需加入编译清单；若为新建目录，建议在 Keil 分组中"
            "同步补充并提交版本管理",
        ]
    elif new_directory:
        steps = [
            f"步骤1/2：新目录（{PureWindowsPath(rel_norm).parent.as_posix()}）需在 "
            "Keil 中确认分组归属，源文件需手动挂接进分组",
            "步骤2/2：若新目录包含头文件，需将其加入 Include Path（Options for "
            "Target → C/C++ → Include Paths）",
        ]
    else:
        return None
    if new_directory and suffix in (".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".inc"):
        steps.append("注意：该文件位于本次新建的目录中，Keil 挂接时请确认路径正确")
    return steps


# --------------------------------------------------------------------------
# 工具 11a：plan_source_edit（纯只读内存计算，绝不写盘）
# --------------------------------------------------------------------------

def plan_source_edit(
    project_root: str,
    rel_path: str,
    operation: str = "modify",
    edits=None,
    profile_path: str | None = None,
) -> dict:
    """生成写入计划（规范第五章五步状态流，顺序不可调换），绝不写盘。

    输入：
      rel_path   相对工程根的文件路径；
      operation  "modify"（行区间替换）| "create"（新建文件）；
      edits      modify：[{"start_line": int, "end_line": int, "new_text": str}]
                 ——1 起始闭区间行替换列表，区间不得重叠（多行追加合并进一条
                 的 new_text）；create：完整新文件内容字符串（原样落盘）。
      profile_path 可选，显式指定 .stm32_copilot.yaml 位置。

    行为：
      1-3 步复用 path_guard.check_write_path（越界防御 → 黑名单硬拦截 →
      白名单/保护区判定，write_mode 由 grade_write_mode 给出）；
      第 4 步块边界校验：仅 modify 且 write_mode=USER_CODE_ONLY 时执行，
      每处 edit 必须完整落在某一对配对 "/* USER CODE BEGIN X */"/
      "/* USER CODE END X */" 内部（X 可为空/数字/Header 等标识符，需配对
      一致；标记行本身不可编辑），任一处越界整体拒绝并指出越界 edit 的
      行号与最近合法块范围；create 无现有标记概念，跳过此步；
      第 5 步计算 base_sha256 与 unified_diff（difflib 标准格式），暂存内存
      计划表等待 apply_source_edit 下一轮显式确认。

    返回：allowed / plan_id / write_mode / base_sha256（create 为 null）/
      unified_diff / keil_sync_todo（新建 .c/.h 或新目录时为 2 步提示）等；
      拒绝时 ok=False、allowed=False、error_code 说明原因。
    限制：计划仅存进程内存，服务重启后丢失（plan_id 失效需重新 plan）；
      plan 24h 未 apply 过期；工程根 .ai_backup/ 备份树不可作为编辑目标。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    root = root.resolve()
    if operation not in ("modify", "create"):
        return _err(ERROR_INVALID_OPERATION,
                    f"operation 必须是 'modify' 或 'create'，收到 {operation!r}")
    normalized, err = _normalize_edits(operation, edits)
    if err is not None:
        return err

    profile, perr = _load_profile_or_error(str(root), profile_path)
    if perr:
        return perr

    # 第 1-3 步：路径越界 → 黑名单 → 白名单/保护区（复用 path_guard，不重新发明）
    dec = path_guard.check_write_path(root, rel_path, profile)
    if not dec.allowed:
        return _err(dec.error_code, dec.reason, rel_path=rel_path,
                    matched_entry=dec.matched_entry)
    rel_norm = dec.rel_path
    abs_p = Path(dec.abs_path)
    write_mode = dec.write_mode
    exists = abs_p.is_file()

    if operation == "modify" and not exists:
        return _err(path_guard.ERROR_FILE_NOT_FOUND,
                    f"operation=modify 但文件不存在: {rel_norm}", rel_path=rel_norm)
    if operation == "create" and exists:
        return _err(ERROR_FILE_ALREADY_EXISTS,
                    f"operation=create 但文件已存在（拒绝覆盖；整文件改写请用 "
                    f"modify 的行区间替换表达）: {rel_norm}", rel_path=rel_norm)

    warnings: list[str] = []
    if write_mode == path_guard.USER_CODE_ONLY and operation == "create":
        warnings.append(
            "新建文件位于 guarded_user_code_dirs 保护目录内（write_mode 强制 "
            "USER_CODE_ONLY）；请自行确认 CubeMX 重新生成不会影响该文件")
    new_directory = operation == "create" and not abs_p.parent.exists()

    # 读原文（纯内存分析）
    if exists:
        try:
            raw = abs_p.read_bytes()
        except OSError as e:
            return _err(path_guard.ERROR_FILE_NOT_FOUND,
                        f"读取目标文件失败: {e}", rel_path=rel_norm)
        enc = detect_encoding(raw)
        if enc == "binary":
            return _err(ERROR_UNSUPPORTED_ENCODING,
                        "目标文件探测为二进制（binary），拒绝按文本编辑",
                        rel_path=rel_norm)
        text = decode_with(raw, enc)
        had_bom_char = text.startswith("\ufeff")  # UTF-16/32 族解码后 BOM 留在首行
        if had_bom_char:
            text = text[1:]
        lines, terms = _split_with_terminators(text)
        base_sha = sha256_bytes(raw)
        newline_style = detect_newline(text)
        # 行区间必须落在现有文件范围内；"追加"用"最后一行替换"表达
        total = len(lines)
        for i, e in enumerate(normalized):
            if e["end_line"] > total:
                return _err(
                    ERROR_INVALID_EDITS,
                    f"edits[{i}] 行区间 [{e['start_line']}, {e['end_line']}] 超出"
                    f"文件总行数 {total}；追加内容请表达为对最后一行的替换"
                    f"（start_line=end_line={total}，new_text=原行+新增行）",
                    rel_path=rel_norm, total_lines=total)
    else:
        raw = None
        enc = "utf-8"          # create 无原编码可保真，统一 utf-8（docstring 已说明）
        had_bom_char = False
        lines, terms = [], []
        base_sha = None
        newline_style = None

    # 第 4 步：块边界校验（仅 modify 且 USER_CODE_ONLY）
    blocks, malformed = _parse_user_code_blocks(lines)
    blocks_info = _blocks_view(blocks)
    violation = None
    if operation == "modify" and write_mode == path_guard.USER_CODE_ONLY:
        for m in malformed:
            warnings.append(f"USER CODE 标记未配对：{m}")
        violation = _check_block_containment(blocks, normalized)
        if violation is not None:
            vi = violation
            near = vi["nearest_block"]
            hint = (f"最近的合法 USER CODE 块：id={near['id']!r}，可编辑内部区间 "
                    f"{near['interior_range']}" if near else
                    "该文件未找到任何配对的 USER CODE BEGIN/END 块，无可编辑区域")
            return _err(
                ERROR_OUTSIDE_USER_CODE_BLOCK,
                f"第 {vi['edit_index']} 处编辑（行 {vi['start_line']}-"
                f"{vi['end_line']}）未完整落在任何一对 USER CODE BEGIN/END "
                f"标记内部（标记行本身不可编辑）。{hint}。USER_CODE_ONLY 模式下"
                "任何一处越界即整体拒绝",
                rel_path=rel_norm,
                write_mode=write_mode,
                violation=vi,
                user_code_blocks=blocks_info,
            )

    # 第 5 步：生成新文本与 unified_diff（纯内存，不触盘）
    if operation == "modify":
        join_nl = _dominant_newline(terms)
        new_text = _splice_edits(lines, terms, normalized, join_nl)
        newline_written_as = join_nl
    else:
        new_text = normalized       # create：完整内容原样落盘
        newline_written_as = None   # create 不做换行转换，保持调用方内容原样
    new_lines = split_source_lines(new_text)
    diff_text = "\n".join(difflib.unified_diff(
        lines, new_lines,
        fromfile=f"a/{rel_norm}", tofile=f"b/{rel_norm}", lineterm=""))
    if exists and diff_text == "":
        warnings.append("编辑后内容与原文一致（unified_diff 为空），该计划无实际改动")

    plan_id = str(uuid.uuid4())
    now = datetime.now()
    record = {
        "plan_id": plan_id,
        "created_at": now,
        "project_root": str(root),
        "rel_path": rel_norm,
        "abs_path": str(abs_p),
        "operation": operation,
        "edits": normalized,
        "write_mode": write_mode,
        "base_sha256": base_sha,
        "encoding": enc,
        "had_bom_char": had_bom_char,
        "dominant_newline": newline_written_as,
        "consumed": False,
    }
    with _STORE_LOCK:
        if len(_PLAN_STORE) >= _MAX_PLANS:
            oldest = min(_PLAN_STORE.values(), key=lambda r: r["created_at"])
            _PLAN_STORE.pop(oldest["plan_id"], None)
        _PLAN_STORE[plan_id] = record

    return {
        "ok": True,
        "allowed": True,
        "plan_id": plan_id,
        "rel_path": rel_norm,
        "operation": operation,
        "write_mode": write_mode,
        "base_sha256": base_sha,
        "unified_diff": diff_text,
        "keil_sync_todo": (_build_keil_sync_todo(rel_norm, new_directory)
                           if operation == "create" else None),
        "new_directory": new_directory,
        "edits_count": (len(normalized) if operation == "modify" else 1),
        "encoding": enc,
        "newline": newline_style,
        "user_code_blocks": (blocks_info if write_mode ==
                             path_guard.USER_CODE_ONLY else None),
        "plan_note": ("计划仅存进程内存（服务重启即失效，24h 未 apply 过期）；"
                      "apply 前目标文件若被改动将被拒绝；本工具绝不写盘"),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# 工具 11b：apply_source_edit（唯一写盘入口；先备份且验证，后写入）
# --------------------------------------------------------------------------

def apply_source_edit(plan_id: str, user_confirmed: bool = False) -> dict:
    """执行已确认的写入计划。执行顺序固定，每步失败立即中止：

      1. plan_id 必须在内存计划表中且未过期、未被消费（一个 plan 只允许成功
         apply 一次：成功后标记 consumed，重复 apply 报 PLAN_ALREADY_APPLIED；
         并发校验失败不消费，文件恢复到基线状态后可重试）；
      2. 二次计算目标文件 SHA-256 与 plan 的 base_sha256 比对——不一致说明
         plan 生成后文件被其他进程/人员改动，返回 CONCURRENT_MODIFICATION，
         绝不静默覆盖（create 计划对应地要求目标文件仍不存在）；
      3. 在内存中按原编码构造新内容字节（原编码无法表示新内容时整体拒绝，
         不做编码转换）；
      4. 备份原文件至 {工程根}/.ai_backup/{timestamp}_{plan_id}/{原相对路径}，
         备份写盘后重新读出并校验 SHA-256 一致，确认成功才进行下一步
         （create 无原文件，跳过备份）；
      5. 写入目标文件，写后重读校验哈希，登记内存快照表；
      返回 snapshot_id 与新 SHA-256。

    snapshot_id = 备份目录名（{timestamp}_{plan_id}），rollback_source_edit
    凭它定位快照。写入保持原编码与原换行习惯（详见模块 docstring 的保真
    规则）；create 以 utf-8 原样写入调用方内容，不做换行转换。
    """
    if not isinstance(plan_id, str) or not plan_id.strip():
        return _err(ERROR_PLAN_NOT_FOUND, "plan_id 为空，必须传 plan_source_edit 返回的 plan_id")
    with _STORE_LOCK:
        rec = _PLAN_STORE.get(plan_id)
        if rec is not None and rec.get("consumed"):
            return _err(ERROR_PLAN_ALREADY_APPLIED,
                        f"plan {plan_id} 已成功执行过一次，拒绝重复 apply"
                        "（防重复写盘）；如需再次修改请重新 plan")
        if rec is not None and _expired(rec):
            _PLAN_STORE.pop(plan_id, None)
            return _err(ERROR_PLAN_EXPIRED,
                        f"plan {plan_id} 生成后超过 "
                        f"{_PLAN_TTL_SECONDS // 3600} 小时未执行，已过期作废；"
                        "请基于最新文件状态重新 plan", plan_id=plan_id)
    if rec is None:
        return _err(ERROR_PLAN_NOT_FOUND,
                    f"内存计划表中不存在 plan_id {plan_id!r}（计划仅存进程内存，"
                    "服务重启后失效需重新 plan；或 plan 已过期/从未生成）")
    if user_confirmed is not True:
        return _err(ERROR_USER_CONFIRMATION_REQUIRED,
                    "apply_source_edit 必须显式传 user_confirmed=true（plan 与 "
                    "apply 强制两步，确认动作属用户授权，不可默认放行）",
                    plan_id=plan_id)

    abs_p = Path(rec["abs_path"])
    rel_norm = rec["rel_path"]
    operation = rec["operation"]

    # 第 2 步：二次哈希比对，防并发覆盖
    if operation == "modify":
        if not abs_p.is_file():
            return _err(ERROR_CONCURRENT_MODIFICATION,
                        f"目标文件在 plan 生成后已不存在（被删除/移动），拒绝执行: "
                        f"{rel_norm}", rel_path=rel_norm)
        try:
            raw = abs_p.read_bytes()
        except OSError as e:
            return _err(ERROR_CONCURRENT_MODIFICATION,
                        f"读取目标文件失败，无法核对基线哈希: {e}", rel_path=rel_norm)
        cur_sha = sha256_bytes(raw)
        if cur_sha != rec["base_sha256"]:
            return _err(
                ERROR_CONCURRENT_MODIFICATION,
                f"目标文件在 plan 生成后被修改（当前 sha256={cur_sha[:16]}…，"
                f"plan 基线={rec['base_sha256'][:16]}…），拒绝静默覆盖；"
                "请基于最新内容重新 plan", rel_path=rel_norm,
                current_sha256=cur_sha, base_sha256=rec["base_sha256"])
    else:  # create：要求目标文件仍不存在
        if abs_p.exists():
            return _err(ERROR_CONCURRENT_MODIFICATION,
                        f"plan 生成后目标文件已被创建（{rel_norm}），拒绝覆盖；"
                        "请重新评估后 plan", rel_path=rel_norm)
        raw = None

    # 第 3 步：内存中构造新内容字节（编码失败在此中止，未触盘）
    if operation == "modify":
        enc = rec["encoding"]
        text = decode_with(raw, enc)
        if rec["had_bom_char"] and text.startswith("\ufeff"):
            text = text[1:]
        lines, terms = _split_with_terminators(text)
        new_text = _splice_edits(lines, terms, rec["edits"], rec["dominant_newline"])
    else:
        enc = rec["encoding"]  # create 固定 utf-8
        new_text = rec["edits"]  # create 计划中 edits 即完整内容
    try:
        payload = new_text.encode(enc)
        if rec["had_bom_char"]:
            payload = "\ufeff".encode(enc) + payload  # 还原 UTF-16/32 族 BOM
    except (UnicodeEncodeError, LookupError) as e:
        return _err(ERROR_ENCODING_NOT_REPRESENTABLE,
                    f"新内容无法按原编码 {enc!r} 编码（保持原编码是硬约束，"
                    f"不做编码转换）：{e}", rel_path=rel_norm, encoding=enc)

    # 第 4 步：备份（modify），写盘后校验通过才允许动目标文件
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_id = f"{ts}_{plan_id}"
    backup_dir = Path(rec["project_root"]) / ".ai_backup" / snapshot_id
    backup_file = None
    if operation == "modify":
        # 按原相对路径结构存放：.ai_backup/{ts}_{plan_id}/Core/Src/gpio.c
        backup_file = backup_dir.joinpath(*rel_norm.split("/"))
        try:
            backup_file.parent.mkdir(parents=True, exist_ok=True)
            backup_file.write_bytes(raw)
            checked = sha256_bytes(backup_file.read_bytes())
        except OSError as e:
            return _err(ERROR_BACKUP_FAILED,
                        f"备份原文件失败（已中止，目标文件未被修改）: {e}",
                        rel_path=rel_norm)
        if checked != cur_sha:
            return _err(ERROR_BACKUP_FAILED,
                        "备份写入后校验哈希与原文不一致，已中止（目标文件未被"
                        "修改）；请检查磁盘后重试", rel_path=rel_norm)

    # 第 5 步：写入目标 + 写后校验
    try:
        abs_p.write_bytes(payload)
        written = abs_p.read_bytes()
    except OSError as e:
        return _err(ERROR_WRITE_FAILED,
                    f"写入目标文件失败: {e}" +
                    (f"（原文件备份已保留于 {backup_dir}，可用 rollback 或人工恢复）"
                     if backup_file else "（create 无备份；文件可能处于半写状态，请人工检查）"),
                    rel_path=rel_norm)
    new_sha = sha256_bytes(written)
    if new_sha != sha256_bytes(payload):
        return _err(ERROR_WRITE_FAILED,
                    "写后重读哈希与预期不一致（磁盘异常？），请人工检查文件与备份",
                    rel_path=rel_norm)

    now = datetime.now()
    rec["consumed"] = True
    rec["consumed_at"] = now
    register_snapshot(snapshot_id, {
        "snapshot_id": snapshot_id,
        "plan_id": plan_id,
        "created_at": now,
        "project_root": rec["project_root"],
        "rel_path": rel_norm,
        "abs_path": str(abs_p),
        "operation": operation,
        "backup_dir": str(backup_dir),
        "backup_file": (str(backup_file) if backup_file else None),
        "backup_sha256": (cur_sha if operation == "modify" else None),
        "new_sha256": new_sha,
    })

    return {
        "ok": True,
        "snapshot_id": snapshot_id,
        "plan_id": plan_id,
        "rel_path": rel_norm,
        "operation": operation,
        "new_sha256": new_sha,
        "backup_path": (backup_file.relative_to(rec["project_root"]).as_posix()
                        if backup_file else None),
        "encoding": enc,
        "newline_written_as": rec["dominant_newline"],
        "note": ("原文件已备份至 .ai_backup/（可 rollback_source_edit 回滚）；"
                 "快照登记表存于进程内存，服务重启后 rollback 凭 snapshot_id "
                 "将找不到快照，备份目录仍可人工恢复"),
    }


def _expired(rec: dict) -> bool:
    age = (datetime.now() - rec["created_at"]).total_seconds()
    return age > _PLAN_TTL_SECONDS


def register_snapshot(snapshot_id: str, record: dict) -> None:
    """向内存快照登记表注册一条快照（含容量淘汰）。

    apply_source_edit 与 keil_project_editor.apply_register_keil_source 共用
    本入口：.uvprojx 的注册写入同样备份到 .ai_backup/{timestamp}_{plan_id}/
    并登记进同一张表，从而 rollback_source_edit 用既有 snapshot_id 语义就能
    回滚编译清单改动——不另起第二套备份/回滚体系。
    """
    record.setdefault("created_at", datetime.now())
    with _STORE_LOCK:
        if len(_SNAPSHOT_STORE) >= _MAX_SNAPSHOTS:
            oldest = min(_SNAPSHOT_STORE.values(), key=lambda r: r["created_at"])
            _SNAPSHOT_STORE.pop(oldest["snapshot_id"], None)
        _SNAPSHOT_STORE[snapshot_id] = record


# --------------------------------------------------------------------------
# 工具 11c：rollback_source_edit（凭 snapshot_id 逐字节还原）
# --------------------------------------------------------------------------

def rollback_source_edit(snapshot_id: str) -> dict:
    """把 .ai_backup/ 中的备份快照逐字节还原至目标路径。

    - modify 快照：备份文件字节写回目标路径，还原后重读目标文件计算
      SHA-256，与备份文件自身 SHA-256 比对，byte_identical=true 才算还原
      成功（方案文档验收指标"回滚后逐字节一致"）；
    - create 快照：还原目标是"文件不存在"——仅当当前文件哈希仍等于 apply
      后记录的新哈希（apply 后无人改过）才删除该文件，否则拒绝并报
      CONCURRENT_MODIFICATION，不吞掉别人的后续修改；
    - 回滚是显式恢复动作：modify 还原前先记录当前内容哈希
      （pre_rollback_sha256）透明上报，不阻止恢复（回滚要救的正是"apply
      之后又改坏"的场景）；
    - snapshot_id 在内存快照登记表中找不到时返回 SNAPSHOT_NOT_FOUND（服务
      重启会清空登记表；备份目录仍在工程根 .ai_backup/ 下，可人工恢复）。
    """
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        return _err(ERROR_SNAPSHOT_NOT_FOUND,
                    "snapshot_id 为空，必须传 apply_source_edit 返回的 snapshot_id")
    with _STORE_LOCK:
        rec = _SNAPSHOT_STORE.get(snapshot_id)
    if rec is None:
        return _err(ERROR_SNAPSHOT_NOT_FOUND,
                    f"内存快照登记表中不存在 {snapshot_id!r}（登记表随服务重启"
                    "清空；备份目录仍在工程根 .ai_backup/ 下，可人工恢复）")
    abs_p = Path(rec["abs_path"])
    rel_norm = rec["rel_path"]

    if rec["operation"] == "modify":
        bf = Path(rec["backup_file"])
        if not bf.is_file():
            return _err(ERROR_BACKUP_FILE_MISSING,
                        f"快照登记存在但备份文件丢失: {bf}（可能被人工清理）",
                        rel_path=rel_norm, snapshot_id=snapshot_id)
        try:
            braw = bf.read_bytes()
        except OSError as e:
            return _err(ERROR_RESTORE_FAILED, f"读取备份文件失败: {e}",
                        rel_path=rel_norm, snapshot_id=snapshot_id)
        b_sha = sha256_bytes(braw)
        pre_sha = sha256_bytes(abs_p.read_bytes()) if abs_p.is_file() else None
        try:
            abs_p.write_bytes(braw)
            now_raw = abs_p.read_bytes()
        except OSError as e:
            return _err(ERROR_RESTORE_FAILED, f"写回目标文件失败: {e}",
                        rel_path=rel_norm, snapshot_id=snapshot_id)
        now_sha = sha256_bytes(now_raw)
        identical = (now_sha == b_sha == rec["backup_sha256"])
        out = {
            "ok": True,
            "snapshot_id": snapshot_id,
            "rel_path": rel_norm,
            "restored_sha256": now_sha,
            "backup_sha256": b_sha,
            "byte_identical": identical,
            "pre_rollback_sha256": pre_sha,
            "backup_path": bf.relative_to(rec["project_root"]).as_posix(),
        }
        if pre_sha is not None and pre_sha != rec["new_sha256"]:
            out["warnings"] = ["目标文件在 apply 之后、回滚之前又被修改过"
                               "（pre_rollback_sha256 与 apply 后哈希不一致），"
                               "已被回滚覆盖；如需找回请检查 .ai_backup 之外的副本"]
        return out

    # create 快照：还原为"文件不存在"
    if not abs_p.exists():
        return {
            "ok": True, "snapshot_id": snapshot_id, "rel_path": rel_norm,
            "restored_state": "already_absent", "byte_identical": None,
            "restored_sha256": None,
            "note": "目标文件已不存在（可能已被手动删除），创建前状态已达成",
        }
    try:
        cur_sha = sha256_bytes(abs_p.read_bytes())
    except OSError as e:
        return _err(ERROR_RESTORE_FAILED, f"读取目标文件失败: {e}",
                    rel_path=rel_norm, snapshot_id=snapshot_id)
    if cur_sha != rec["new_sha256"]:
        return _err(ERROR_CONCURRENT_MODIFICATION,
                    "文件在 apply 之后又被修改过（回滚将删除该文件并丢失这些"
                    "改动），已拒绝；请人工确认后再处理",
                    rel_path=rel_norm, current_sha256=cur_sha)
    try:
        abs_p.unlink()
    except OSError as e:
        return _err(ERROR_RESTORE_FAILED, f"删除 apply 创建的文件失败: {e}",
                    rel_path=rel_norm, snapshot_id=snapshot_id)
    return {
        "ok": True, "snapshot_id": snapshot_id, "rel_path": rel_norm,
        "restored_state": "file_removed", "byte_identical": None,
        "restored_sha256": None,
        "note": "已删除 apply 创建的文件（还原到创建前状态）；新建的父目录保留",
    }


# --------------------------------------------------------------------------
# 测试辅助：清空内存登记表（仅测试使用，生产调用方勿用）
# --------------------------------------------------------------------------

def _reset_stores() -> None:
    """清空 plan/snapshot 内存登记表（pytest 用例间隔离用）。"""
    with _STORE_LOCK:
        _PLAN_STORE.clear()
        _SNAPSHOT_STORE.clear()


PLAN_SOURCE_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "rel_path": {"type": "string",
                     "description": "相对工程根的文件路径（正/反斜杠均可）"},
        "operation": {"type": "string", "enum": ["modify", "create"],
                      "description": "modify=行区间替换；create=新建文件"},
        "edits": {
            "description": "modify：[{\"start_line\": int, \"end_line\": int, "
                           "\"new_text\": str}]（1 起始闭区间，区间不得重叠，"
                           "new_text 传空串即删除区间）；create：完整新文件内容"
                           "字符串",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下",
        },
    },
    "required": ["project_root", "rel_path", "operation", "edits"],
}

PLAN_SOURCE_EDIT_DESCRIPTION = (
    "生成写入计划（绝不写盘）：走 path_guard 越界防御/黑名单/白名单三级判定，"
    "USER_CODE_ONLY 模式下逐条校验编辑是否完整落在配对的 USER CODE BEGIN/END "
    "块内部，越界整体拒绝（OUTSIDE_USER_CODE_BLOCK）。返回 plan_id、"
    "base_sha256、unified_diff 与新建文件的 Keil 手动挂接 2 步提示。"
    "必须先 plan 再 apply（两步事务，apply 仅接受 plan 输出的 plan_id）。"
)

APPLY_SOURCE_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "plan_id": {"type": "string",
                    "description": "plan_source_edit 返回的计划 ID（唯一合法入口，"
                                   "无绕过 plan 的直写后门）"},
        "user_confirmed": {"type": "boolean",
                           "description": "必须显式传 true，代表用户已确认执行写入"},
    },
    "required": ["plan_id", "user_confirmed"],
}

APPLY_SOURCE_EDIT_DESCRIPTION = (
    "执行已确认的写入计划：二次 SHA-256 校验防并发覆盖（文件在 plan 后被改即"
    "拒绝）→ 原文件备份至 .ai_backup/{timestamp}_{plan_id}/ 并校验备份完整 → "
    "按原编码与原换行习惯写入 → 返回 snapshot_id 与新 SHA-256。"
    "同一 plan 只能成功 apply 一次；保持 GBK/UTF-8、CRLF/LF/MIXED 原样不转换。"
)

ROLLBACK_SOURCE_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "snapshot_id": {"type": "string",
                        "description": "apply_source_edit 返回的快照 ID"},
    },
    "required": ["snapshot_id"],
}

ROLLBACK_SOURCE_EDIT_DESCRIPTION = (
    "把 .ai_backup/ 中的备份快照逐字节还原至目标路径并校验（回滚后 SHA-256 与"
    "备份一致才算成功）。modify 快照恢复原文件；create 快照在文件未被二次修改"
    "的前提下删除以还原创建前状态。快照登记表存于进程内存，服务重启后凭 "
    "snapshot_id 将找不到快照（备份目录仍在，可人工恢复）。"
)
