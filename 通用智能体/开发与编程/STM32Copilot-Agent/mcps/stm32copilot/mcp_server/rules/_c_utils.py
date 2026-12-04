# -*- coding: utf-8 -*-
"""包内公共 C 扫描设施（模块名以 _ 开头，不参与规则发现）。

全部为轻量文本启发式，与 get_symbol 的分类启发式同一口径：不追求
100% C 语法正确，已知局限写在各函数 docstring；关键命中建议人工复核。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ISR（中断/异常服务）上下文识别的两种约定（与方案文档一致）：
#   1. 函数名以 _IRQHandler 结尾（CMSIS 命名约定，不限文件）；
#   2. 中断向量表实现文件（CubeMX 生成，如 stm32h7xx_it.c）内定义的全部
#      函数——它们运行在中断/异常上下文，与 _IRQHandler 同等禁止阻塞。
#      方案文档点名 stm32h7xx_it.c；泛化为 "<stem>_it.c" 文件名模式。
_IT_FILE_SUFFIX = "_it"

# 形似函数定义但实为控制流的关键字（仅 _it.c 文件全函数扫描模式需要排除；
# _IRQHandler 名字匹配不受此表影响）
_CONTROL_KEYWORDS = frozenset(
    {"if", "for", "while", "switch", "return", "else", "do", "case", "goto"})

# 函数定义头（宽松）：类型样前缀 + 名字(参数列表)，"{" 可在同行（单行
# 函数体）或缺省（K&R 换行体）。不锚定行尾：单行体 "{" 后还有函数体内容；
# 调用语句（行尾 ";"）虽也可能被匹配为"无 brace 定义头"，但
# _find_body_start 找不到下一非空行行首 "{" 即放弃，不会误判成函数。
# 参数段不含嵌套括号（函数指针参数等复杂声明不识别，启发式局限）
_FUNC_DEF_RE = re.compile(
    r"^\s*(?:[A-Za-z_][\w\*\s]*?)?\b([A-Za-z_]\w*)\s*\(([^;{}()]*)\)\s*(\{)?")


@dataclass
class IsrSpan:
    """一个 ISR 函数体跨度（行号 0 基，body_end 含）。"""

    name: str
    def_line: int      # 函数定义头所在行
    body_start: int    # "{" 所在行
    body_end: int      # 配对 "}" 所在行（含）


def strip_comments(lines: list[str]) -> list[str]:
    """剥除 C 注释（// 与跨行 /* */），字符串/字符字面量内容屏蔽为空格。

    返回与输入等长的行列表：注释与字面量内容替换为空格，保持行号与列位
    对齐，便于命中位置回溯。字面量内容屏蔽而非保留——规则扫描不关心
    字符串内容（如日志格式串里的 "HAL_Delay(1)"），屏蔽可消除此类文本
    误报。已知局限：字符字面量与字符串混排的极端转义（如 '"'）可能干扰
    状态判断——嵌入式 ISR 源码中罕见，接受该启发式局限。
    """
    out: list[str] = []
    in_block = False
    for line in lines:
        buf: list[str] = []
        i = 0
        n = len(line)
        in_str = False
        in_char = False
        while i < n:
            c = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block:
                if c == "*" and nxt == "/":
                    in_block = False
                    buf.append("  ")
                    i += 2
                else:
                    buf.append(" ")  # 块注释内容同样屏蔽为空格
                    i += 1
            elif in_str or in_char:
                quote = '"' if in_str else "'"
                buf.append(" ")
                if c == "\\" and nxt:
                    buf.append(" ")
                    i += 2
                    continue
                if c == quote:
                    in_str = False
                    in_char = False
                i += 1
            else:
                if c == "/" and nxt == "/":
                    buf.append(" " * (n - i))  # 行注释：剩余整行替换为空格
                    break
                if c == "/" and nxt == "*":
                    in_block = True
                    buf.append("  ")
                    i += 2
                    continue
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_char = True
                buf.append(" " if (in_str or in_char) else c)
                i += 1
        out.append("".join(buf))
    return out


def _find_body_start(stripped: list[str], def_line: int,
                     brace_on_def: bool) -> int:
    """定位函数体 "{"：定义行自带（brace_on_def）或下一非空行行首。

    下一非空行不以 "{" 开头视为原型声明，返回 -1。
    """
    if brace_on_def:
        return def_line
    j = def_line + 1
    total = len(stripped)
    while j < total and not stripped[j].strip():
        j += 1
    if j < total and stripped[j].lstrip().startswith("{"):
        return j
    return -1


def find_isr_functions(stripped: list[str], rel_path: str) -> list[IsrSpan]:
    """从剥好注释的行列表中提取 ISR 函数体跨度（按定义行升序）。

    识别约定见模块 docstring：函数名 *_IRQHandler（任何文件），或
    "<stem>_it.c" 文件内的全部函数定义（控制关键字排除）。

    已知局限（启发式）：函数体 brace 深度计数基于文本扫描，字符串字面量
    中的 { } 会干扰计数（ISR 源码中罕见）；参数列表含嵌套括号的复杂
    定义头不识别；通过宏展开生成的函数定义不识别。
    """
    file_wide = is_it_file(rel_path)
    spans: list[IsrSpan] = []
    total = len(stripped)
    i = 0
    while i < total:
        m = _FUNC_DEF_RE.match(stripped[i])
        if m is None:
            i += 1
            continue
        name = m.group(1)
        is_irq_handler = name.endswith("_IRQHandler")
        if not is_irq_handler:
            if not file_wide or name.lower() in _CONTROL_KEYWORDS:
                i += 1
                continue
        body_start = _find_body_start(stripped, i, m.group(3) is not None)
        if body_start < 0:
            i += 1
            continue  # 原型声明，无函数体
        # brace 深度计数到归零
        depth = 0
        body_end = -1
        for j in range(body_start, total):
            for ch in stripped[j]:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
            if depth == 0:
                body_end = j
                break
        if body_end < 0:
            # 花括号不配对（截断文件等）：保守取文件尾，避免漏检
            body_end = total - 1
        spans.append(IsrSpan(name=name, def_line=i, body_start=body_start,
                             body_end=body_end))
        i = body_end + 1
    return spans


def is_it_file(rel_path: str) -> bool:
    """判断文件是否中断向量表实现文件（"<stem>_it.c" 模式，大小写不敏感）。

    stm32h7xx_it.c -> True；main.c -> False。
    """
    name = rel_path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0].lower()
    return stem.endswith(_IT_FILE_SUFFIX)
