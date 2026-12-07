"""项目开发交付卡片渲染器（只汇总门禁工具结果，绝不越权放行）。"""

from __future__ import annotations


def _badge(verdict: str) -> str:
    v = (verdict or "unknown").lower()
    mapping = {
        "ready": "PASS (ready)",
        "pass": "PASS",
        "pass_with_notes": "PASS (with notes)",
        "needs_completion": "NEEDS_FIX (待补全)",
        "needs_revision": "NEEDS_FIX (需整改)",
        "needs_fix": "NEEDS_FIX",
        "blocked": "BLOCKED",
        "block": "BLOCKED",
    }
    return mapping.get(v, v.upper())


def render_delivery_card(
    project_name: str,
    spec: dict | None = None,
    quality: dict | None = None,
    security: dict | None = None,
    contract: dict | None = None,
    testing: dict | None = None,
) -> dict:
    """将五大工程检查结果汇总为标准 Markdown 交付卡。

    规则（DEV-06-04）：
    - 卡片只汇总，不新增主观判断；
    - 安全出现 block / blocker，或规格/测试被 blocked，或契约返回 needs_fix 时，
      整体 status 必定为 needs_fix，严禁标记为 ready_for_handoff。
    """
    proj = (project_name or "").strip()
    if not proj:
        raise ValueError("project_name 不能为空")

    rows: list[tuple[str, str, str]] = []
    blockers: list[str] = []
    warnings: list[str] = []

    def _inspect(label: str, data: dict | None, hard_gate: bool = True) -> None:
        if not data:
            rows.append((label, "NOT_RUN (未检查)", "缺少该环节检查结果"))
            if hard_gate:
                blockers.append(f"{label}尚未执行")
            return
        v = str(data.get("verdict", "unknown")).lower()
        summary = str(data.get("summary", ""))
        rows.append((label, _badge(v), summary))

        if v in ("block", "blocked", "needs_fix"):
            blockers.append(f"{label}：{summary or v}")
        elif v in ("needs_revision", "needs_completion"):
            if hard_gate:
                blockers.append(f"{label}：{summary or v}")
            else:
                warnings.append(f"{label}：{summary or v}")
        elif v == "pass_with_notes":
            warnings.append(f"{label}：{summary or v}")

        # 额外双重保险：若 security 含 blocker 计数 > 0，强制加入 blockers
        if label == "门禁二：安全扫描":
            sec_counts = data.get("counts") or {}
            if int(sec_counts.get("blocker", 0)) > 0 and not any(label in b for b in blockers):
                blockers.append(f"{label}存在 {sec_counts['blocker']} 项 blocker 级漏洞")

    _inspect("门禁一：需求规格", spec, hard_gate=True)
    _inspect("代码结构质量", quality, hard_gate=False)
    _inspect("门禁二：安全扫描", security, hard_gate=True)
    _inspect("门禁三：契约一致性", contract, hard_gate=True)
    _inspect("门禁三：测试质量", testing, hard_gate=True)

    if blockers:
        status = "needs_fix"
        verdict_cn = "不可直接交付（存在未清零门禁阻断项，仅可交付草稿 + 整改清单）"
    elif warnings:
        status = "ready_with_notes"
        verdict_cn = "满足交付门禁（含提示级改进建议，最终合并与上线由人工确认）"
    else:
        status = "ready_for_handoff"
        verdict_cn = "满足全部交付门禁（最终代码运行验证与合入由人类开发者确认）"

    lines = [
        f"## 工程交付检查卡：{proj}",
        "",
        f"- **综合状态**：`{status}` — {verdict_cn}",
        "",
        "| 检查环节 | 判定状态 | 关键摘要 |",
        "| --- | --- | --- |",
    ]
    for label, badge, summary in rows:
        safe_summary = summary.replace("|", "\\|")
        lines.append(f"| {label} | {badge} | {safe_summary} |")

    if blockers:
        lines.extend(["", "### 必须清零的阻断项"])
        for idx, b in enumerate(blockers, start=1):
            lines.append(f"{idx}. {b}")

    if warnings:
        lines.extend(["", "### 建议改进项（非阻断）"])
        for idx, w in enumerate(warnings, start=1):
            lines.append(f"{idx}. {w}")

    lines.extend(
        [
            "",
            "> 说明：本交付卡仅汇总静态规则引擎的确定性校验结果；代码实际运行与测试用例执行须在目标开发环境由人工确认。",
        ]
    )

    return {
        "project_name": proj,
        "status": status,
        "blocker_count": len(blockers),
        "warning_count": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "markdown": "\n".join(lines),
    }
