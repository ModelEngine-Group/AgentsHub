# -*- coding: utf-8 -*-
"""交付卡片渲染。

把各平台的检查结果汇总成一张可读的交付卡，供主智能体直接贴给用户。
卡片只做汇总与排序，不新增判断——所有结论都来自传入的检查结果，
避免「卡片说通过、明细里有 block」这类自相矛盾。
"""

from __future__ import annotations

from .platforms import PLATFORMS

_STATUS_LABEL = {
    "pass": "通过",
    "pass_with_notes": "通过（有提示）",
    "needs_revision": "待修改",
    "needs_fix": "待修正",
    "block": "不通过",
    "blocked": "缺前置条件",
    "inconsistent": "不一致",
    "ready": "可发布",
    "consistent": "一致",
}

# 状态严重度：只有「缺前置条件」才是 blocked（无法继续），
# 单平台的 block 属于「必须修改但可修复」，归入 needs_fix，
# 否则卡片会把「改两句话就能发」的稿件报成不可交付。
_ORDER = {
    "blocked": 0,
    "block": 1,
    "inconsistent": 1,
    "needs_revision": 1,
    "needs_fix": 1,
    "needs_completion": 1,
    "pass_with_notes": 2,
    "pass": 3,
    "consistent": 3,
    "ready": 3,
}


def _label(v: str) -> str:
    return _STATUS_LABEL.get(v, v or "未知")


def _overall(rows: list[dict], consistency: dict | None) -> tuple[str, list[str]]:
    todos: list[str] = []
    worst = 3
    for row in rows:
        for key in ("spec_verdict", "compliance_verdict"):
            v = row.get(key)
            if not v:
                continue
            worst = min(worst, _ORDER.get(v, 1))
    if consistency:
        v = consistency.get("verdict")
        if v:
            worst = min(worst, _ORDER.get(v, 1))

    for row in rows:
        name = row.get("platform_display") or row.get("platform", "")
        if row.get("spec_verdict") in ("block", "needs_revision"):
            for issue in (row.get("spec_issues") or [])[:3]:
                if issue.get("level") in ("block", "warn"):
                    todos.append(f"[{name}] {issue.get('message', '')}")
        if row.get("compliance_verdict") in ("block", "needs_revision"):
            for hit in (row.get("compliance_hits") or [])[:2]:
                todos.append(f"[{name}] 「{hit.get('word', '')}」→ {hit.get('suggestion', '')}")
    if consistency:
        for issue in (consistency.get("issues") or []):
            if issue.get("level") == "warn":
                todos.append(f"[一致性] {issue.get('message', '')}")

    status = {0: "blocked", 1: "needs_fix", 2: "pass_with_notes", 3: "ready"}[worst]
    return status, todos[:12]


def render_distribution_card(
    rows: list[dict],
    consistency: dict | None = None,
    brief: dict | None = None,
    max_todos: int = 8,
) -> dict:
    """汇总多平台交付状态，返回 markdown 卡片与结构化状态。

    Args:
        rows: 每个平台一项，字段可含 ``platform``、``platform_display``、``title``、
            ``title_chars``、``body_chars``、``spec_verdict``、``spec_issues``、
            ``compliance_verdict``、``compliance_hits``、``title_score``、``duration``。
        consistency: ``check_consistency`` 的返回值，可选。
        brief: ``check_brief`` 的返回值，可选，用于在卡片头部标注前置条件。
        max_todos: 待办最多显示条数。
    """
    if not rows:
        return {
            "status": "empty",
            "markdown": "## 交付检查\n\n未提供任何平台版本，无法汇总。",
            "todos": [],
            "rows": [],
        }

    for row in rows:
        key = row.get("platform")
        if key and not row.get("platform_display"):
            meta = PLATFORMS.get(key)
            row["platform_display"] = meta["display"] if meta else key

    status, todos = _overall(rows, consistency)

    lines: list[str] = []
    lines.append("## 全渠道交付检查")
    lines.append("")
    head = f"**总体状态**：{_label(status)}　|　**渠道数**：{len(rows)}"
    if consistency:
        head += f"　|　**一致性**：{_label(consistency.get('verdict'))}"
    lines.append(head)
    if brief and brief.get("verdict"):
        lines.append(f"**选题简报**：{_label(brief.get('verdict'))}（覆盖率 {int((brief.get('coverage') or 0) * 100)}%）")
    lines.append("")

    lines.append("| 渠道 | 标题字数 | 正文字数 | 体例 | 合规 | 标题分 |")
    lines.append("| --- | ---: | ---: | --- | --- | ---: |")
    for row in rows:
        name = row.get("platform_display") or row.get("platform", "")
        ts = row.get("title_chars", "-")
        bs = row.get("body_chars", "-")
        spec = _label(row.get("spec_verdict", "")) if row.get("spec_verdict") else "-"
        comp = _label(row.get("compliance_verdict", "")) if row.get("compliance_verdict") else "-"
        score = row.get("title_score")
        score_s = f"{score:g}" if isinstance(score, (int, float)) else "-"
        lines.append(f"| {name} | {ts} | {bs} | {spec} | {comp} | {score_s} |")
    lines.append("")

    if todos:
        lines.append("### 待处理")
        lines.append("")
        for i, t in enumerate(todos[:max_todos], 1):
            lines.append(f"{i}. {t}")
        if len(todos) > max_todos:
            lines.append(f"{len(todos) - max_todos} 条未显示，见各平台明细。")
        lines.append("")
    else:
        lines.append("### 待处理")
        lines.append("")
        lines.append("无。各渠道体例与合规检查均未发现需修改项。")
        lines.append("")

    if consistency and consistency.get("coverage"):
        lines.append("### 核心信息覆盖")
        lines.append("")
        cov = "　|　".join(f"{k} {int(v * 100)}%" for k, v in consistency["coverage"].items())
        lines.append(cov)
        lines.append("")

    lines.append("---")
    lines.append("*字数口径：中文按字、英文按词、数字按串。平台规格为社区通行经验值，发布前请以平台后台为准。*")

    return {
        "status": status,
        "status_label": _label(status),
        "markdown": "\n".join(lines),
        "todos": todos,
        "row_count": len(rows),
        "rows": [
            {
                "platform": r.get("platform"),
                "platform_display": r.get("platform_display"),
                "spec_verdict": r.get("spec_verdict"),
                "compliance_verdict": r.get("compliance_verdict"),
            }
            for r in rows
        ],
    }
