# -*- coding: utf-8 -*-
"""规则 isr_blocking：中断服务函数内调用阻塞型 API 检测。

方案文档点名的真实嵌入式常见缺陷：ISR 内调用 HAL_Delay / osDelay 等
阻塞 API——SysTick 抢占失效、RTOS 调度器被非任务上下文调用，轻则延时
失真，重则系统卡死。

检测范围（本版实现；复杂模式留后续规则迭代）：
  - 阻塞 API 清单：HAL_Delay / osDelay（方案文档点名的两个，列表开放
    扩充）；while 死循环等待标志位等复杂模式不在本版范围；
  - ISR 上下文识别：函数名 *_IRQHandler（CMSIS 约定）或 "<stem>_it.c"
    中断向量表文件内全部函数（见 _c_utils.find_isr_functions）。

已知局限（启发式口径同 get_symbol）：
  - 通过宏间接调用（#define BLOCK() HAL_Delay(1) 后调 BLOCK()）不识别；
  - 函数指针间接调用不识别；函数体 brace 计数为文本级启发式。
"""

from __future__ import annotations

import re

from ._c_utils import find_isr_functions, strip_comments
from . import RuleContext, make_finding

RULE_META = {
    "rule_id": "isr_blocking",
    "severity": "error",
    "description": "中断服务函数内调用阻塞型 API（HAL_Delay / osDelay）",
}

# 方案文档点名的阻塞型 API；后续迭代在此扩充（如 vTaskDelay 等非
# FromISR 的 RTOS API）
BLOCKING_APIS: tuple[str, ...] = ("HAL_Delay", "osDelay")

# 各 API 的调用判定（整词 + 紧跟 "("，排除注释与纯文本提及——调用前
# 统一走 strip_comments 剥注释；字符串字面量内的提及由 strip_comments
# 的字符串感知保留，此处整词+括号仍可能命中字符串内文本，属可接受误报率）
_BLOCKING_CALL_RES = tuple(
    re.compile(rf"\b{re.escape(api)}\s*\(") for api in BLOCKING_APIS)

# 函数体扫描只对实现文件有意义
_IMPLEMENTATION_SUFFIXES = (".c", ".cpp", ".cxx", ".cc")


def run(ctx: RuleContext) -> list:
    findings = []
    for unit in ctx.files:
        if not unit.rel_path.lower().endswith(_IMPLEMENTATION_SUFFIXES):
            continue
        stripped = strip_comments(unit.lines)
        for span in find_isr_functions(stripped, unit.rel_path):
            for i in range(span.body_start, span.body_end + 1):
                eff = stripped[i]
                for api, rx in zip(BLOCKING_APIS, _BLOCKING_CALL_RES):
                    if rx.search(eff) is None:
                        continue
                    findings.append(make_finding(
                        rule_id=RULE_META["rule_id"],
                        severity=RULE_META["severity"],
                        rel_path=unit.rel_path,
                        line=i + 1,
                        snippet=unit.lines[i].strip(),
                        message=(
                            f"中断服务函数 {span.name} 内调用阻塞型 API "
                            f"{api}()：ISR 中阻塞会导致 SysTick 抢占失效/"
                            f"调度器被非任务上下文调用，系统可能卡死；"
                            f"请改为置标志位，由主循环或任务侧处理"
                        ),
                    ))
                    break  # 同一行命中一个 API 即报，避免同行重复计数
    return findings
