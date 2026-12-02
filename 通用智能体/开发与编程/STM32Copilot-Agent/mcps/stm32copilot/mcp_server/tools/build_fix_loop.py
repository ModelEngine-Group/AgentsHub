# -*- coding: utf-8 -*-
"""工具 18 / 19：start_fix_loop、continue_fix_loop（"写码→编译→修错"循环的编排刹车层）。

命名说明：模块名 build_fix_loop 取"围绕构建的修复循环"（fix loop around
run_keil_build）之意，与两工具名 start_fix_loop / continue_fix_loop 对齐；
对应交接清单任务 13 与规范文档第七节 M2 预留钩子——"封装 UV4.exe -b 调用，
自动对接 read_build_log 形成'写码→编译→修错'循环（硬编码 max_retries = 3
防止死循环）"。该闭环职责拆成两层：run_keil_build（diagnostics.py，已完成）
只做单次构建、重试计数恒 0；重试计数与刹车职责明确留给本模块。

职责边界（本模块只做两件事，其余一律不做）：
1. 重试计数刹车：max_retries=3 硬编码（方案文档原话，不开放为可配置参数）。
   一次 start_fix_loop / 一次 continue_fix_loop 各触发恰好一次 run_keil_build、
   各计一次尝试；第 3 次尝试仍失败即强制终态 LOOP_EXHAUSTED——没有任何参数
   组合能绕过：超时、启动失败乃至参数非法等工具级失败同样计次（刹车只认
   次数不认失败原因），防止调用方用 timeout_sec 等参数把硬上限变成软限制。
   刹车是 per-loop 的：start 本身不设总量限制，重新 start 即开启独立计 3 次
   预算的新循环——"该不该继续修"属调用方/用户的决策，不是本工具的职责。
2. 强制复核检查点：每次 continue 必须携带 justification，纯机械校验三条——
   非空字符串、去首尾空白后 ≥20 字符、与上一次不完全相同（strip 后比较，
   加空格/换行的复制粘贴同样拒绝）。⚠️ 校验是纯机械性的：本工具不调用任何
   LLM、不做任何语义理解，没有能力也不应该判断"这个修复理由是否真的合理"
   ——理由质量属调用方（智能体）自己的推理工作，本工具只挡"空白/过短/
   原样复读"三种敷衍形态。

与 plan_source_edit / apply_source_edit 的关系：平行工具，本模块与它们之间
没有任何调用关系。实际改代码由调用方自行走 plan→apply，本工具只在改码之间
触发构建并执行刹车。

构建成功判定口径（与 run_keil_build 的 ok 语义区分开）：build_success =
run_keil_build 返回 ok=True（调用链路完整）且日志含权威汇总行
（summary_line_found=True）且汇总行 error 数为 0。warning 不阻止成功——
warning-only 构建（exit_code=1、0 Error）固件已产出，warning 处理不是本
循环职责，exit_code/warning_count 始终在 last_build 中透传给调用方；无汇总
行（构建未正常完成/日志不可解析）一律视为未成功，循环保持开放。

登记表：进程内存 dict（模块级，复用 safe_editor.py plan/snapshot 的同款
模式与说明风格），MCP 服务进程重启即丢失：loop 丢失 → continue 返回
LOOP_NOT_FOUND，需重新 start_fix_loop（可接受的设计，接口规范明确不要求
持久化到磁盘数据库）。TTL 2 小时自创建起算，比 plan 的 24h 短得多——
循环是机器节奏的活跃会话产物（构建实测秒级、改码走 plan/apply 也是秒级），
挂起超过 2 小时意味着会话本身已中断，此时丢弃循环、重新 start 的代价仅
一次构建；而源码树长时间漂移后，旧循环的 justification 链与尝试历史已失去
参考价值。容量上限 64 条，超出淘汰最旧（正在开放的循环同样可能被淘汰，
与 plan 同款接受）。并发：校验与尝试序号预占在同一次持锁内完成，构建调用
在锁外执行（run_keil_build 实测秒级，绝不持锁等待）。
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime

from . import diagnostics
from .diagnostics import _DEFAULT_BUILD_TIMEOUT_SEC

# ---- 常量 ----
_MAX_RETRIES = 3               # 方案文档原话硬编码：防止"写码→编译→修错"死循环
_LOOP_TTL_SECONDS = 2 * 3600   # 循环自创建起 2h 未推进即过期（理由见模块 docstring）
_MAX_LOOPS = 64                # 登记表容量上限，超出淘汰最旧（同 safe_editor 口径）
_MIN_JUSTIFICATION_CHARS = 20  # justification 去首尾空白后的最小长度

# ---- 错误码 ----
ERROR_LOOP_NOT_FOUND = "LOOP_NOT_FOUND"            # loop_id 不在内存登记表
ERROR_LOOP_EXPIRED = "LOOP_EXPIRED"                # loop 超过 TTL 未推进
ERROR_LOOP_CLOSED = "LOOP_CLOSED"                  # loop 已因构建成功终态关闭
ERROR_LOOP_EXHAUSTED = "LOOP_EXHAUSTED"            # 尝试次数已用尽（硬刹车）
ERROR_INVALID_JUSTIFICATION = "INVALID_JUSTIFICATION"      # 缺失/空白/过短
ERROR_DUPLICATE_JUSTIFICATION = "DUPLICATE_JUSTIFICATION"  # 与上一次完全相同

# ---- 终态原因（terminal_reason 取值）----
TERMINAL_BUILD_SUCCESS = "BUILD_SUCCESS"
TERMINAL_LOOP_EXHAUSTED = "LOOP_EXHAUSTED"

# ---- 内存登记表（MCP 服务进程内；重启即清空，属可接受设计，见模块 docstring）----
_LOOP_STORE: dict[str, dict] = {}
_STORE_LOCK = threading.Lock()


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _expired(rec: dict) -> bool:
    age = (datetime.now() - rec["created_at"]).total_seconds()
    return age > _LOOP_TTL_SECONDS


def _build_succeeded(build: dict) -> bool:
    """构建成功判定（口径见模块 docstring）：ok + 权威汇总行 + 0 Error。"""
    return (build.get("ok") is True
            and build.get("summary_line_found") is True
            and build.get("error_count") == 0)


def _validate_justification(justification) -> tuple[str | None, dict | None]:
    """纯机械校验 justification 的结构部分，返回 (去空白文本, 错误 dict)。

    只查两条：非空字符串、strip 后 ≥ 长度下限。与上一次的比较需要登记表
    中的记录，在 continue_fix_loop 的持锁段完成（同样纯机械：strip 后
    完全相等即拒绝）。
    """
    if not isinstance(justification, str):
        return None, _err(ERROR_INVALID_JUSTIFICATION,
                          f"justification 必须是非空字符串，收到 "
                          f"{type(justification).__name__}")
    j = justification.strip()
    if not j:
        return None, _err(ERROR_INVALID_JUSTIFICATION,
                          "justification 不能为空或纯空白——每次 continue 必须"
                          "携带一句说明（本次为什么值得再构建一次）")
    if len(j) < _MIN_JUSTIFICATION_CHARS:
        return None, _err(
            ERROR_INVALID_JUSTIFICATION,
            f"justification 去首尾空白后长度 {len(j)} 低于下限 "
            f"{_MIN_JUSTIFICATION_CHARS}（纯机械校验：只挡敷衍性空话，不评估"
            "内容质量——请如实说明本次实际改动或新的判断）")
    return j, None


def _attempts_summary(rec: dict) -> list[dict]:
    """历次尝试链的紧凑摘要（构建详情看 start/continue 返回的 last_build）。"""
    out = []
    for a in rec["attempts"]:
        b = a["build"]
        out.append({
            "attempt_no": a["attempt_no"],
            "justification": a["justification"],
            "build_success": a["build_success"],
            "exit_code": b.get("exit_code"),
            "error_count": b.get("error_count"),
            "warning_count": b.get("warning_count"),
        })
    return out


# --------------------------------------------------------------------------
# 工具 18：start_fix_loop —— 开始一轮修错循环（触发第 1 次构建）
# --------------------------------------------------------------------------

def start_fix_loop(
    project_root: str,
    target: str | None = None,
    timeout_sec: float | int = _DEFAULT_BUILD_TIMEOUT_SEC,
    profile_path: str | None = None,
) -> dict:
    """开始一轮"写码→编译→修错"修错循环：触发第 1 次构建并登记循环状态。

    ⚠️ 与 run_keil_build 同级的有副作用工具：真实触发一次 UV4 构建（产物
    刷新 + 新增时间戳日志）。本工具不调用任何 LLM、不读写/不修改任何源码
    ——怎么改代码由调用方自行走 plan_source_edit/apply_source_edit（与本
    工具组平行、无调用关系）；本工具只做重试计数刹车与强制复核检查点。

    参数：
      project_root  工程根目录（与其余工具一致）。
      target        可选，构建 Target 名；省略取 profile.active_target。
                    continue_fix_loop 缺省沿用首次构建实际使用的值。
      timeout_sec   可选，单次构建超时秒数（默认 120）；continue 缺省沿用。
      profile_path  可选，显式指定 .stm32_copilot.yaml 位置；continue 缺省沿用。

    返回（ok=True 时）：loop_id（后续 continue 的唯一凭证）、last_build
    （本次构建完整结果，含 error/warning 详情与结构化 diagnostics）、
    attempts_used=1、max_retries=3（硬编码，方案文档原话）、
    attempts_remaining、build_success、terminal/terminal_reason、
    attempts_summary（尝试链摘要）。首次构建成功（权威汇总行 0 Error）→
    直接终态关闭（terminal_reason=BUILD_SUCCESS）；失败 → 循环保持开放，
    由调用方决定是否 continue_fix_loop。首次构建为工具级失败（UV4 未配置/
    超时等，run_keil_build 返回 ok=False）→ 不创建循环、不计任何尝试，
    透传错误并附 loop_created=False。
    """
    build = diagnostics.run_keil_build(
        project_root=project_root, target=target,
        timeout_sec=timeout_sec, profile_path=profile_path)
    if not build.get("ok"):
        # 工具级失败（配置缺失/超时/启动失败等，非编译报错）：不创建循环、
        # 不计尝试——循环只在拿到一次真实构建结果（成功或编译报错）后才建立
        out = dict(build)
        out["loop_created"] = False
        out["note"] = ("首次构建未完成（工具级失败，非编译报错），未创建修错"
                       "循环、未消耗任何尝试次数；请先修复环境/配置后重新 "
                       "start_fix_loop")
        return out

    succeeded = _build_succeeded(build)
    loop_id = str(uuid.uuid4())
    now = datetime.now()
    rec = {
        "loop_id": loop_id,
        "created_at": now,
        "project_root": build["project_root"],
        "target": build["target"],
        "timeout_sec": timeout_sec,
        "profile_path": profile_path,
        "attempts_used": 1,
        "max_retries": _MAX_RETRIES,
        "attempts": [{
            "attempt_no": 1,
            "at_time": now,
            "justification": None,  # 第 1 次构建是循环起点，无需理由
            "build": build,
            "build_success": succeeded,
        }],
        "last_justification": None,
        "terminal": succeeded,
        "terminal_reason": TERMINAL_BUILD_SUCCESS if succeeded else None,
        "closed_at": now if succeeded else None,
    }
    with _STORE_LOCK:
        if len(_LOOP_STORE) >= _MAX_LOOPS:
            oldest = min(_LOOP_STORE.values(), key=lambda r: r["created_at"])
            _LOOP_STORE.pop(oldest["loop_id"], None)
        _LOOP_STORE[loop_id] = rec

    return {
        "ok": True,
        "loop_created": True,
        "loop_id": loop_id,
        "project_root": build["project_root"],
        "target": build["target"],
        "attempts_used": rec["attempts_used"],
        "max_retries": _MAX_RETRIES,
        "attempts_remaining": 0 if succeeded else _MAX_RETRIES - 1,
        "build_success": succeeded,
        "terminal": succeeded,
        "terminal_reason": rec["terminal_reason"],
        "last_build": build,
        "attempts_summary": _attempts_summary(rec),
        "next_step_hint": (
            "构建成功（权威汇总行 0 Error），循环已直接终态关闭"
            "（BUILD_SUCCESS），无需也不应再 continue_fix_loop"
            if succeeded else
            "构建失败——循环保持开放等待 continue_fix_loop；实际改代码请由"
            "调用方自行走 plan_source_edit/apply_source_edit（与本工具平行、"
            "无调用关系），完成后以 ≥20 字符且与上一次不同的 justification "
            "继续"),
    }


# --------------------------------------------------------------------------
# 工具 19：continue_fix_loop —— 继续下一次尝试（justification 复核 + 硬刹车）
# --------------------------------------------------------------------------

def continue_fix_loop(
    loop_id: str,
    justification: str,
    target: str | None = None,
    timeout_sec: float | int | None = None,
) -> dict:
    """继续既有修错循环的下一次尝试：机械校验 justification 后触发第 N 次构建。

    ⚠️ 同 start_fix_loop：真实触发一次构建；不调用任何 LLM、不修改任何
    代码、不判断 justification 的语义合理性（那是调用方自己的推理工作）。

    执行顺序（固定）：
      1. justification 结构校验：非空字符串、去首尾空白后 ≥20 字符
         （INVALID_JUSTIFICATION）；
      2. loop_id 有效性：存在（LOOP_NOT_FOUND）、未过期（LOOP_EXPIRED，
         TTL 2h 自创建起算）、未终态（按终态原因返回 LOOP_EXHAUSTED 或
         LOOP_CLOSED）；
      3. 尝试次数硬闸：attempts_used < max_retries=3，否则 LOOP_EXHAUSTED
         ——即使 justification 写得再详细也硬性拒绝，不开后门；
      4. 与上一次 justification 不完全相同（strip 后比较，
         DUPLICATE_JUSTIFICATION）；
      5. 触发一次 run_keil_build（target/timeout 缺省沿用循环当前配置，
         显式传参则覆盖并同步回循环供后续沿用）。本次尝试无论结果如何均
         计一次——包括工具级失败（超时/启动失败/参数非法），保证没有任何
         参数组合能绕过第 3 次强制终态。

    返回（ok=True 时）：attempts_used、attempts_remaining、build_success、
    terminal/terminal_reason、last_build（本次构建完整结果；工具级失败时
    其内层 ok=False 并带 error_code）、attempts_summary。第 3 次仍失败 →
    强制终态 LOOP_EXHAUSTED 并返回结构化 intervention（需要用户介入的说明
    与建议动作）；构建成功 → 终态 BUILD_SUCCESS。
    """
    # 第 1 步：justification 结构校验（不依赖登记表，先于 loop 查找）
    j, jerr = _validate_justification(justification)
    if jerr is not None:
        return jerr

    if not isinstance(loop_id, str) or not loop_id.strip():
        return _err(ERROR_LOOP_NOT_FOUND,
                    "loop_id 为空，必须传 start_fix_loop 返回的 loop_id")

    with _STORE_LOCK:
        rec = _LOOP_STORE.get(loop_id)
        was_expired = False
        if rec is not None and _expired(rec):
            _LOOP_STORE.pop(loop_id, None)
            rec, was_expired = None, True
        if rec is None:
            if was_expired:
                return _err(
                    ERROR_LOOP_EXPIRED,
                    f"修错循环 {loop_id} 创建后超过 "
                    f"{_LOOP_TTL_SECONDS // 3600} 小时未推进，已过期作废"
                    "（源码树长时间漂移后，旧循环的 justification 链与尝试"
                    "历史已失去参考价值）；请重新 start_fix_loop 开新循环",
                    loop_id=loop_id)
            return _err(
                ERROR_LOOP_NOT_FOUND,
                f"内存登记表中不存在 loop_id {loop_id!r}（循环仅存进程内存，"
                "服务重启后失效需重新 start_fix_loop；或已过期/从未创建）",
                loop_id=loop_id)
        # 第 2 步续：未终态
        if rec["terminal"]:
            if rec["terminal_reason"] == TERMINAL_LOOP_EXHAUSTED:
                return _err(
                    ERROR_LOOP_EXHAUSTED,
                    f"修错循环 {loop_id} 已在 {_MAX_RETRIES} 次尝试全部失败后"
                    "强制终态（LOOP_EXHAUSTED）——无论 justification 写得多"
                    "详细，本工具不再触发任何构建；请人工介入：复核 "
                    "attempts_summary 与最近一次 last_build.diagnostics 后，"
                    "由用户决定修改代码/配置，再重新 start_fix_loop（新循环"
                    "独立计 3 次预算）",
                    loop_id=loop_id, terminal_reason=rec["terminal_reason"],
                    attempts_used=rec["attempts_used"],
                    max_retries=rec["max_retries"])
            return _err(
                ERROR_LOOP_CLOSED,
                f"修错循环 {loop_id} 已因构建成功终态关闭（BUILD_SUCCESS，"
                f"第 {rec['attempts_used']} 次尝试 0 Error）；无需继续",
                loop_id=loop_id, terminal_reason=rec["terminal_reason"],
                attempts_used=rec["attempts_used"])
        # 第 3 步：尝试次数硬闸（防御性第二道闸——正常状态流下 attempts_used
        # 达上限即强制终态，此分支实际不可达；保留它保证"上限不可绕过"不
        # 依赖状态流自身的正确性）
        if rec["attempts_used"] >= rec["max_retries"]:
            return _err(
                ERROR_LOOP_EXHAUSTED,
                f"修错循环 {loop_id} 的尝试次数已用尽"
                f"（attempts_used={rec['attempts_used']} ≥ "
                f"max_retries={rec['max_retries']}），拒绝继续",
                loop_id=loop_id)
        # 第 4 步：与上一次 justification 比较（strip 后完全相等即拒绝）
        prev = rec["last_justification"]
        if prev is not None and j == prev:
            return _err(
                ERROR_DUPLICATE_JUSTIFICATION,
                "justification 与上一次的完全相同（去首尾空白后比较，加空格/"
                "换行的复制粘贴同样拒绝）——重复理由不能作为再次构建的复核"
                "说明；请写明与上次不同的实际改动或新判断")
        # 序号预占：构建在锁外执行，本次尝试的序号先占住
        attempt_no = rec["attempts_used"] + 1

    # 第 5 步：触发一次构建（锁外）；显式传参覆盖并同步回循环配置
    target_used = target if target is not None else rec["target"]
    timeout_used = timeout_sec if timeout_sec is not None else rec["timeout_sec"]
    build = diagnostics.run_keil_build(
        project_root=rec["project_root"], target=target_used,
        timeout_sec=timeout_used, profile_path=rec["profile_path"])
    succeeded = _build_succeeded(build)
    now = datetime.now()
    exhausted = (not succeeded) and attempt_no >= _MAX_RETRIES

    with _STORE_LOCK:
        rec["attempts_used"] = attempt_no
        rec["target"] = target_used
        rec["timeout_sec"] = timeout_used
        rec["last_justification"] = j
        rec["attempts"].append({
            "attempt_no": attempt_no,
            "at_time": now,
            "justification": j,
            "build": build,
            "build_success": succeeded,
        })
        if succeeded or exhausted:
            rec["terminal"] = True
            rec["terminal_reason"] = (TERMINAL_BUILD_SUCCESS if succeeded
                                      else TERMINAL_LOOP_EXHAUSTED)
            rec["closed_at"] = now

    out = {
        "ok": True,
        "loop_id": loop_id,
        "justification": j,
        "attempts_used": attempt_no,
        "max_retries": _MAX_RETRIES,
        "attempts_remaining": 0 if rec["terminal"] else _MAX_RETRIES - attempt_no,
        "build_success": succeeded,
        "terminal": rec["terminal"],
        "terminal_reason": rec["terminal_reason"],
        "last_build": build,
        "attempts_summary": _attempts_summary(rec),
    }
    if succeeded:
        out["next_step_hint"] = ("构建成功（权威汇总行 0 Error），循环已终态"
                                 "关闭（BUILD_SUCCESS）")
    elif exhausted:
        out["intervention"] = {
            "required": True,
            "reason": (f"第 {attempt_no} 次构建仍未成功，max_retries="
                       f"{_MAX_RETRIES} 已用尽，循环强制终态（LOOP_EXHAUSTED）"
                       "——刹车只认次数不认失败原因，justification 写得再好"
                       "也换不来额外尝试"),
            "attempts_used": attempt_no,
            "max_retries": _MAX_RETRIES,
            "loop_id": loop_id,
            "suggested_actions": [
                "人工复核 last_build.diagnostics 与 attempts_summary，判断"
                "失败模式（编译错误 / 环境问题）",
                "由用户决定后续：修改代码/工程配置/环境后重新 start_fix_loop"
                "（新循环独立计 3 次预算）",
                "实际改代码请走 plan_source_edit/apply_source_edit（与本工具"
                "平行，本工具绝不自行修改任何代码）",
            ],
        }
    else:
        hint = "构建仍失败、循环保持开放"
        if build.get("ok") is False:
            hint += (f"——本次为工具级失败（last_build.error_code="
                     f"{build.get('error_code')}，非编译报错），但同样消耗了"
                     "一次尝试（刹车只认次数，无参数组合可绕过）")
        hint += (f"；剩余 {_MAX_RETRIES - attempt_no} 次尝试，改码后以与本次"
                 "不同的 justification 调 continue_fix_loop")
        out["next_step_hint"] = hint
    return out


# --------------------------------------------------------------------------
# 测试辅助：清空内存登记表（仅测试使用，生产调用方勿用）
# --------------------------------------------------------------------------

def _reset_loops() -> None:
    """清空修错循环内存登记表（pytest 用例间隔离用）。"""
    with _STORE_LOCK:
        _LOOP_STORE.clear()


START_FIX_LOOP_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "target": {
            "type": "string",
            "description": "可选：构建 Target 名；省略时取 profile.active_target"
                           "（continue_fix_loop 缺省沿用首次实际使用的值）",
        },
        "timeout_sec": {
            "type": "number", "default": 120,
            "description": "单次构建超时秒数（透传 run_keil_build；超时返回"
                           "结构化 BUILD_TIMEOUT，不创建循环不计尝试；"
                           "continue 缺省沿用）",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下"
                           "（continue 缺省沿用）",
        },
    },
    "required": ["project_root"],
}

START_FIX_LOOP_DESCRIPTION = (
    "开始一轮'写码→编译→修错'修错循环：触发第 1 次真实 Keil 构建（副作用同 "
    "run_keil_build：产物刷新 + 新增时间戳日志）并登记循环，返回 loop_id、"
    "构建结果 last_build、attempts_used=1、max_retries=3（硬编码）。首次构建"
    "权威汇总行 0 Error 即直接终态关闭（warning 不阻止成功）；失败则循环保持"
    "开放，由调用方自行改码（plan_source_edit/apply_source_edit，与本工具"
    "平行）后用 continue_fix_loop 继续。首次构建为工具级失败时不创建循环、"
    "不计尝试。本工具不调用 LLM、不决定怎么改代码，只做重试计数刹车与强制"
    "复核检查点。"
)

CONTINUE_FIX_LOOP_SCHEMA = {
    "type": "object",
    "properties": {
        "loop_id": {
            "type": "string",
            "description": "start_fix_loop 返回的循环 ID（唯一合法入口）",
        },
        "justification": {
            "type": "string",
            "description": "本次重试的修复说明：非空、去首尾空白后 ≥20 字符、"
                           "与上一次不完全相同（纯机械校验，不评估内容质量；"
                           "重复理由被拒后请写实际改动）",
        },
        "target": {
            "type": "string",
            "description": "可选：覆盖本次构建的 Target（并同步为循环后续缺省）",
        },
        "timeout_sec": {
            "type": "number",
            "description": "可选：覆盖本次构建超时秒数（并同步为循环后续缺省）",
        },
    },
    "required": ["loop_id", "justification"],
}

CONTINUE_FIX_LOOP_DESCRIPTION = (
    "继续修错循环的下一次构建尝试。justification 机械校验（非空、≥20 字符、"
    "与上一次不同——纯机械、不评估语义质量）→ loop 有效性（存在 / 未过期 "
    "2h / 未终态）→ 尝试硬闸（attempts_used < max_retries=3，达到即 "
    "LOOP_EXHAUSTED，justification 再详细也拒绝，无任何参数可绕过）→ 触发"
    "一次构建（无论编译报错、超时还是参数失败均计一次）。第 3 次仍失败强制"
    "终态并返回结构化 intervention（需要用户介入）；构建成功（0 Error）终态"
    "关闭。target/timeout_sec 缺省沿用循环当前配置，显式传参则覆盖。本工具"
    "不调用 LLM、不修改任何代码。"
)
