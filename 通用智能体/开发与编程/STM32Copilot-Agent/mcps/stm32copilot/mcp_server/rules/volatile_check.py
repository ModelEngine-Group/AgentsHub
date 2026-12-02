# -*- coding: utf-8 -*-
"""规则 volatile_check：ISR 写入的全局变量声明缺少 volatile 检测。

方案文档点名的经典 ISR 共享变量优化缺陷：中断服务函数里被赋值、同时
主循环读取的全局变量若声明时无 volatile，开启优化后编译器可能把主循环
里的读取折叠成只读一次寄存器，导致"中断改了值主循环看不到"。

实现为方案文档允许的简化版本（如实声明简化范围）：
  检测对象 = scope 内头文件（*.h）中声明的全局变量 + ISR 函数体内对该
  变量的直接写操作；命中的修复点在头文件声明行（加 volatile 修饰）。

简化范围（本版不覆盖，避免做成"看起来能跑却查不到真实问题"的假规则）：
  - 仅查头文件声明：在 .c 文件内定义、无头文件 extern 声明的（如 ISR
    所在 .c 的 static 全局）不检测；
  - 仅查直接写：通过指针间接写（*(uint32_t*)ADDR = x / p->field = x）、
    通过宏间接写（#define INC(x) ((x)++)）不识别；
  - 一行多变量声明（extern int a, b;）仅识别最后一个名字；
  - 同一变量多处声明时以首个声明行的 volatile 为准；
  - 不做跨编译单元数据流分析（主循环是否真的读取该变量不追踪——
    "ISR 写全局"本身即高风险模式，宁可保守上报）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ._c_utils import find_isr_functions, strip_comments
from . import RuleContext, make_finding

RULE_META = {
    "rule_id": "volatile_check",
    "severity": "warning",
    "description": "ISR 写入的全局变量声明缺少 volatile（共享变量优化缺陷）",
}

# 头文件全局变量声明（宽松）：可选 extern/const/volatile 前缀 + 类型样
# 段 + 变量名 + 可选数组维度 + 分号；排除函数原型（名字后紧跟 "(" 不匹配）
_HEADER_DECL_RE = re.compile(
    r"^\s*(?:extern\s+)?(?:static\s+)?(?:const\s+)?(?:volatile\s+)?"
    r"[\w\*][\w\*,\*\s]*?\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*;")

# 写操作判定（对变量本身）：直接赋值/复合赋值（含数组元素）、前后缀自增自减
#   =[^=]     —— 排除 ==；<= / >= 不落在任何备选分支（< 与 > 不是运算类首字符）
#   <<= >>=_  —— 移位复合赋值
#   [+\-*/%&|^]= —— 算术/位复合赋值
_ASSIGN_OP = r"(?:<<=|>>=|[+\-*/%&|^]=|=(?!=))"


def _writes_var(eff: str, var: str) -> bool:
    """判定剥好注释的行内是否对 var 发生"写"（赋值/复合赋值/自增自减）。"""
    esc = re.escape(var)
    pat = (rf"\b{esc}\b\s*(?:\[[^\]]*\])?\s*{_ASSIGN_OP}"
           rf"|\b{esc}\b\s*(?:\+\+|--)"
           rf"|(?:\+\+|--)\s*{esc}\b")
    return re.search(pat, eff) is not None


def _is_declaration_line(eff: str, var: str) -> bool:
    """判定该行 var 首次出现处是否为"带类型前缀的声明"（局部定义+初始化）。

    与 get_symbol 的类型样前缀判定同思路：var 前有非空、不含 "=" 的
    类型样前缀即视为声明行；前缀剥去尾随 "*" 后为空（如 "*p = x" 的
    解引用写）不算声明。
    """
    m = re.search(rf"\b{re.escape(var)}\b", eff)
    if m is None:
        return False
    prefix = eff[:m.start()].strip()
    if not prefix or "=" in prefix:
        return False
    core = prefix.rstrip("*").strip()
    if not core:
        return False  # "*p = ..." 是对指向物的写，不是声明
    return re.fullmatch(r"[\w\s\*,\(\)\[\]]*", prefix) is not None


@dataclass
class _Decl:
    var: str
    rel_path: str
    line: int          # 声明行（1 基）——修复点（加 volatile）
    snippet: str
    has_volatile: bool


def _collect_header_decls(ctx: RuleContext) -> dict:
    """收集 scope 内全部头文件的全局变量声明（首个声明为准）。"""
    decls: dict[str, _Decl] = {}
    for unit in ctx.files:
        if not unit.rel_path.lower().endswith(".h"):
            continue
        stripped = strip_comments(unit.lines)
        for i, eff in enumerate(stripped):
            s = eff.strip()
            if not s or s.startswith(("typedef", "#")) or "{" in s:
                continue  # typedef / 预处理 / 类型定义体不参与
            m = _HEADER_DECL_RE.match(eff)
            if m is None:
                continue
            var = m.group(1)
            if var in decls:
                continue
            decls[var] = _Decl(
                var=var,
                rel_path=unit.rel_path,
                line=i + 1,
                snippet=unit.lines[i].strip(),
                has_volatile=re.search(r"\bvolatile\b", eff) is not None,
            )
    return decls


_IMPL_SUFFIXES = (".c", ".cpp", ".cxx", ".cc")


def run(ctx: RuleContext) -> list:
    decls = _collect_header_decls(ctx)
    if not decls:
        return []

    # 第一遍：收集每个缺 volatile 变量的全部 ISR 写入位置
    writes: dict[str, list[str]] = {}
    for unit in ctx.files:
        if not unit.rel_path.lower().endswith(_IMPL_SUFFIXES):
            continue
        stripped = strip_comments(unit.lines)
        for span in find_isr_functions(stripped, unit.rel_path):
            for i in range(span.body_start, span.body_end + 1):
                eff = stripped[i]
                for var, d in decls.items():
                    if d.has_volatile:
                        continue  # 声明已含 volatile，无缺陷
                    if _is_declaration_line(eff, var):
                        continue  # 局部声明+初始化，不是对全局的写
                    if _writes_var(eff, var):
                        writes.setdefault(var, []).append(
                            f"{span.name}（{unit.rel_path}:{i + 1}）")

    # 第二遍：每个缺 volatile 且被 ISR 写过的变量出一条 Finding
    # （修复点 = 头文件声明行；同一变量被多个 ISR 写入合并为一条，
    # message 列出全部写入位置，fingerprint 按声明位置恒定）
    findings = []
    for var, d in decls.items():
        if d.has_volatile or var not in writes:
            continue
        findings.append(make_finding(
            rule_id=RULE_META["rule_id"],
            severity=RULE_META["severity"],
            rel_path=d.rel_path,
            line=d.line,
            snippet=d.snippet,
            message=(
                f"全局变量 {var}（声明于 {d.rel_path}:{d.line}，无 volatile）"
                f"被以下中断服务函数写入：{'、'.join(writes[var])}；"
                f"编译器开启优化后主循环对它的读取可能被折叠，导致中断"
                f"改值主循环不可见；请在声明处加 volatile 修饰"
            ),
        ))
    return findings
