"""需求规格门禁校验（Gate 1）与 MVP 工作量经验估算。"""

from __future__ import annotations

import re

from .stacks import resolve_stack

_PLACEHOLDERS = {
    "tbd",
    "todo",
    "n/a",
    "na",
    "none",
    "null",
    "待定",
    "暂无",
    "无",
    "待补充",
    "后续补充",
    "暂未确定",
    "随便",
    "都行",
    "xxx",
    "...",
}

_REQUIRED_CORE = ("project_name", "target_users", "core_features", "tech_stack")
_RECOMMENDED_ARCH = ("modules", "api_contracts", "non_functional")

_FIELD_LABELS = {
    "project_name": "项目名称",
    "target_users": "目标用户与使用场景",
    "core_features": "核心功能列表（至少 2 项）",
    "tech_stack": "目标技术栈",
    "modules": "核心模块拆分（至少 2 个模块）",
    "api_contracts": "接口或核心函数契约（如 POST /api/orders）",
    "non_functional": "非功能约束（性能/安全/部署环境等）",
}

_FIELD_EXAMPLES = {
    "project_name": "例如：CampusTaskHub（校园协作任务看板）",
    "target_users": "例如：5–20 人的高校课程项目小组，需要拆分任务与追踪进度",
    "core_features": "例如：[\"创建与分配任务\", \"看板状态流转\", \"到期提醒与统计导出\"]",
    "tech_stack": "例如：python-fastapi（或 ts-node-express / go-gin）",
    "modules": "例如：[\"api/routes\", \"services/task_service\", \"repositories/task_repo\"]",
    "api_contracts": "例如：[\"POST /api/tasks\", \"GET /api/tasks/{id}\", \"PATCH /api/tasks/{id}/status\"]",
    "non_functional": "例如：[\"单接口 P95 < 200ms\", \"JWT 鉴权\", \"Docker Compose 一键启动\"]",
}


def _is_placeholder(val: object) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        cleaned = re.sub(r"[\s\-_。，,.!！?？]+", "", val).lower()
        return (not cleaned) or (cleaned in _PLACEHOLDERS) or (val.strip().lower() in _PLACEHOLDERS)
    if isinstance(val, (list, tuple, set)):
        valid = [x for x in val if not _is_placeholder(x)]
        return len(valid) == 0
    if isinstance(val, dict):
        return len(val) == 0
    return False


def _normalize_list(val: object) -> list[str]:
    if isinstance(val, str):
        parts = [p.strip() for p in re.split(r"[;；\n]+", val) if p.strip()]
        return [p for p in parts if not _is_placeholder(p)]
    if isinstance(val, (list, tuple)):
        out: list[str] = []
        for item in val:
            if isinstance(item, dict):
                # 兼容 {"method": "POST", "path": "/api/items"} 或 {"name": "..."}
                method = str(item.get("method", "")).strip().upper()
                path = str(item.get("path", "")).strip()
                if method and path:
                    out.append(f"{method} {path}")
                elif item.get("name") and not _is_placeholder(item.get("name")):
                    out.append(str(item["name"]).strip())
            elif isinstance(item, str) and not _is_placeholder(item):
                out.append(item.strip())
        return out
    return []


def check_spec_completeness(spec: dict) -> dict:
    """门禁一：校验需求与架构规格是否齐备。

    返回 verdict:
    - blocked: 缺少核心字段或占位值，严禁进入核心代码生成
    - needs_completion: 核心已齐，但架构细节（模块/接口契约/非功能约束）偏薄
    - ready: 规格齐备，可放行进入编码阶段
    """
    if not isinstance(spec, dict):
        raise ValueError("spec 必须是字典对象")

    missing_core: list[dict] = []
    thin_items: list[dict] = []
    present: list[str] = []

    # 核心四项检查
    for field in _REQUIRED_CORE:
        val = spec.get(field)
        if field == "core_features":
            items = _normalize_list(val)
            if len(items) == 0:
                missing_core.append(
                    {
                        "field": field,
                        "label": _FIELD_LABELS[field],
                        "reason": "未提供有效核心功能或仅为占位符",
                        "example": _FIELD_EXAMPLES[field],
                    }
                )
            elif len(items) == 1:
                present.append(field)
                thin_items.append(
                    {
                        "field": field,
                        "label": _FIELD_LABELS[field],
                        "reason": "仅提供 1 条核心功能，建议补充至少 2 条主流程以界定模块边界",
                        "example": _FIELD_EXAMPLES[field],
                    }
                )
            else:
                present.append(field)
        else:
            if _is_placeholder(val):
                missing_core.append(
                    {
                        "field": field,
                        "label": _FIELD_LABELS[field],
                        "reason": "缺失或为无效占位值（如 TBD/待定）",
                        "example": _FIELD_EXAMPLES[field],
                    }
                )
            elif isinstance(val, str) and len(val.strip()) < 3 and field != "project_name":
                missing_core.append(
                    {
                        "field": field,
                        "label": _FIELD_LABELS[field],
                        "reason": "描述过短，不足以指导架构设计",
                        "example": _FIELD_EXAMPLES[field],
                    }
                )
            else:
                present.append(field)

    # 架构三项检查
    modules = _normalize_list(spec.get("modules"))
    contracts = _normalize_list(spec.get("api_contracts"))
    nfr = _normalize_list(spec.get("non_functional"))

    if len(modules) < 2:
        thin_items.append(
            {
                "field": "modules",
                "label": _FIELD_LABELS["modules"],
                "reason": "模块拆分不足 2 个，易导致单文件耦合",
                "example": _FIELD_EXAMPLES["modules"],
            }
        )
    else:
        present.append("modules")

    if len(contracts) == 0:
        thin_items.append(
            {
                "field": "api_contracts",
                "label": _FIELD_LABELS["api_contracts"],
                "reason": "缺少显式接口/函数契约，后续无法做契约—代码—文档三方核验",
                "example": _FIELD_EXAMPLES["api_contracts"],
            }
        )
    else:
        present.append("api_contracts")

    if len(nfr) == 0:
        thin_items.append(
            {
                "field": "non_functional",
                "label": _FIELD_LABELS["non_functional"],
                "reason": "未说明性能、安全或部署约束",
                "example": _FIELD_EXAMPLES["non_functional"],
            }
        )
    else:
        present.append("non_functional")

    # 识别技术栈是否在推荐基线中
    stack_raw = str(spec.get("tech_stack") or "").strip()
    matched_stack = resolve_stack(stack_raw) if stack_raw and not _is_placeholder(stack_raw) else None

    if missing_core:
        verdict = "blocked"
        next_question = f"请先明确「{missing_core[0]['label']}」（{missing_core[0]['example']}）。"
        summary = f"门禁一阻断（blocked）：缺少 {len(missing_core)} 项核心规格（{'、'.join(m['field'] for m in missing_core)}），不得启动代码生成。"
    elif len(contracts) == 0 or len(modules) < 2:
        verdict = "needs_completion"
        next_question = f"核心需求已齐，但建议先补齐「{thin_items[0]['label']}」再进入编码。"
        summary = f"门禁一待补全（needs_completion）：核心四项齐全，另有 {len(thin_items)} 项架构细节偏薄。"
    else:
        verdict = "ready"
        next_question = ""
        note = f"（另有 {len(thin_items)} 项可选优化建议）" if thin_items else ""
        summary = f"门禁一通过（ready）：需求与架构规格齐全{note}，可分派核心代码生成。"

    return {
        "verdict": verdict,
        "gate_passed": verdict == "ready",
        "present_fields": present,
        "missing_core": missing_core,
        "thin_items": thin_items,
        "matched_stack": matched_stack["id"] if matched_stack else None,
        "suggested_next_question": next_question,
        "summary": summary,
    }


def estimate_effort(
    module_count: int,
    endpoint_count: int = 0,
    complexity: str = "medium",
    has_auth: bool = False,
    has_database: bool = True,
) -> dict:
    """按工程经验基准估算 MVP 开发与测试工作量（人时）。"""
    if module_count <= 0:
        raise ValueError("module_count 必须为正整数")
    if endpoint_count < 0:
        raise ValueError("endpoint_count 不能为负数")

    multipliers = {"low": 0.75, "medium": 1.0, "high": 1.45}
    comp_key = (complexity or "medium").strip().lower()
    if comp_key not in multipliers:
        raise ValueError("complexity 只能是 low / medium / high")
    mult = multipliers[comp_key]

    arch_hours = round((2.0 + 0.5 * module_count) * mult, 1)
    coding_hours = round((3.0 * module_count + 1.2 * endpoint_count + (3.0 if has_database else 0.0) + (4.0 if has_auth else 0.0)) * mult, 1)
    review_hours = round(max(1.5, coding_hours * 0.2), 1)
    qa_doc_hours = round(max(2.0, coding_hours * 0.35), 1)
    total_hours = round(arch_hours + coding_hours + review_hours + qa_doc_hours, 1)
    est_days = round(total_hours / 6.0, 1)  # 按每日有效深度编码 6 小时折算

    phases = [
        {"phase": "M1 架构与契约冻结", "hours": arch_hours, "deliverable": "模块划分、API Schema、ADR 决策"},
        {"phase": "M2 核心功能实现", "hours": coding_hours, "deliverable": "分层源码与本地可运行入口"},
        {"phase": "M3 安全与规范审查", "hours": review_hours, "deliverable": "安全清零清单与复杂度整改"},
        {"phase": "M4 测试与文档交付", "hours": qa_doc_hours, "deliverable": "单测套件、部署 README 与交付卡"},
    ]

    return {
        "complexity": comp_key,
        "inputs": {
            "module_count": module_count,
            "endpoint_count": endpoint_count,
            "has_auth": bool(has_auth),
            "has_database": bool(has_database),
        },
        "total_hours": total_hours,
        "estimated_person_days": est_days,
        "breakdown": phases,
        "estimate_basis": "工程经验模型估算（按每日 6 小时有效编码折算），非硬性排期承诺，实际耗时受团队熟练度与外部联调影响。",
        "summary": f"预计 MVP 总工作量约 {total_hours} 人时（约 {est_days} 人日，复杂度 {comp_key}）。",
    }
