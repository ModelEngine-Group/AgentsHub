# -*- coding: utf-8 -*-
"""静态规则插件插槽（规范第六章：Static Rule Plugins）。

统一产出标准 Finding 结构。规则模块接入约定：
  模块内导出两个约定成员：
    RULE_META  —— dict：rule_id / severity / description（severity 取
                  "error" | "warning" | "info"）
    run(ctx)   —— 函数：RuleContext -> list[Finding]
  无 RULE_META 的模块视为包内公共设施（如 _c_utils.py），不参与规则发现；
  以下划线开头的模块名同样跳过（双保险）。

check_static_rules（tools/diagnostics.py）是调度器：扫描本包内全部规则
模块逐条执行并汇总去重；规则本身互不感知，通过 _c_utils 共享 ISR 识别
等扫描设施。
"""

from __future__ import annotations

import hashlib
import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path

# 单次执行的 Finding 输出上限（防规则失控刷屏；截断时附 findings_truncated）
MAX_FINDINGS = 500

_ALLOWED_SEVERITIES = ("error", "warning", "info")


@dataclass(frozen=True)
class SourceUnit:
    """单个已读入内存的扫描单元（引擎统一读取，规则不做任何文件 IO）。"""

    rel_path: str
    lines: list[str]


@dataclass
class RuleContext:
    """传给每条规则的上下文：工程根 + 默认/自定义 scope 内的源码单元。"""

    project_root: Path
    files: list[SourceUnit]


@dataclass(frozen=True)
class Finding:
    """规则命中结果（规范 4.4 / 第六章统一结构）。

    fingerprint 用于对抗审查复核与消融实验的去重统计：取
    rule_id | rel_path | line 的 SHA-1 前 12 位——同一规则同一位置恒定，
    行号变动即变；snippet 与 message 随行给出，足以人工复核。
    """

    rule_id: str
    severity: str
    rel_path: str
    line: int
    snippet: str
    message: str
    fingerprint: str

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "rel_path": self.rel_path,
            "line": self.line,
            "snippet": self.snippet,
            "message": self.message,
            "fingerprint": self.fingerprint,
        }


def make_finding(rule_id: str, severity: str, rel_path: str, line: int,
                 snippet: str, message: str) -> Finding:
    """规则构造 Finding 的统一入口：自动计算去重指纹、校验 severity。"""
    if severity not in _ALLOWED_SEVERITIES:
        raise ValueError(
            f"severity 必须是 {_ALLOWED_SEVERITIES} 之一，收到 {severity!r}")
    fp = hashlib.sha1(f"{rule_id}|{rel_path}|{line}".encode("utf-8", "replace"))
    return Finding(rule_id=rule_id, severity=severity, rel_path=rel_path,
                   line=line, snippet=snippet, message=message,
                   fingerprint=fp.hexdigest()[:12])


def load_rule_modules() -> tuple[list[tuple[str, object]], list[str]]:
    """发现并导入本包内全部规则模块。

    返回 (modules, load_errors)：modules 为 (模块名, 模块对象) 列表（按
    模块名排序），仅收录导出了合法 RULE_META 与 run(ctx) 的模块；单条
    规则导入失败或接口缺失记入 load_errors，不中断整体执行——单条规则
    损坏不影响其余规则运行。
    """
    mods: list[tuple[str, object]] = []
    errors: list[str] = []
    for m in pkgutil.iter_modules(__path__):
        if m.name.startswith("_"):
            continue  # 下划线开头的模块是包内公共设施，不参与规则发现
        try:
            mod = importlib.import_module(f".{m.name}", __name__)
        except Exception as e:  # noqa: BLE001——单条规则导入失败不拖垮引擎
            errors.append(f"{m.name}: 导入失败 {e!r}")
            continue
        meta = getattr(mod, "RULE_META", None)
        if not isinstance(meta, dict) or "rule_id" not in meta:
            continue  # 无 RULE_META 的模块是公共设施，不是规则
        if (meta.get("severity") not in _ALLOWED_SEVERITIES
                or not callable(getattr(mod, "run", None))):
            errors.append(
                f"{m.name}: RULE_META.severity 非法或缺 run(ctx) 函数")
            continue
        mods.append((m.name, mod))
    mods.sort(key=lambda t: t[0])
    return mods, errors
