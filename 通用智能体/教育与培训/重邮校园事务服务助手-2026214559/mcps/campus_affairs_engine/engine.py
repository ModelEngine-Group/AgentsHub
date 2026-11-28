"""确定性工具引擎：事项定位、部门查询、材料核对、流程步骤、服务卡片。

只使用标准库；所有返回内容均为演示数据，不带真实办理承诺。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "knowledge" / "index.json"
PROCESS_PATH = ROOT / "knowledge" / "processes.json"
DEMO_NOTICE = "演示数据，以学校官方通知为准。"


def load_points() -> list[dict[str, Any]]:
    if not INDEX_PATH.exists():
        return []
    with INDEX_PATH.open(encoding="utf-8") as fh:
        return list(json.load(fh).get("points", []))


def _load_processes() -> list[dict[str, Any]]:
    if not PROCESS_PATH.exists():
        return []
    with PROCESS_PATH.open(encoding="utf-8") as fh:
        return list(json.load(fh).get("processes", []))


def _normalize(text: str) -> str:
    return re.sub(r"[\s，。；、（）()\[\]{}:：,./\\<>\"'《》]+", " ", str(text or "")).strip().lower()


def _bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", _normalize(text))
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def locate_service_topic(query: str, limit: int = 3) -> dict[str, Any]:
    """按关键词定位校园事务编号 XY-xx-xx。"""
    grams = _bigrams(query)
    needle = _normalize(query)
    scored: list[dict[str, Any]] = []

    for point in load_points():
        score = 0
        if point["id"].lower() in needle:
            score += 20
        if _normalize(point["title"]) in needle:
            score += 10
        for kw in point.get("keywords", []):
            kw_norm = _normalize(kw)
            if kw_norm and kw_norm in needle:
                score += 4
            score += len(grams & _bigrams(kw)) * 2
        if score >= 4:
            scored.append(
                {
                    "id": point["id"],
                    "title": point["title"],
                    "chapter": point["chapter"],
                    "page": point["page"],
                    "score": score,
                    "summary": point["summary"],
                }
            )

    scored.sort(key=lambda item: (-item["score"], item["id"]))
    limit = max(1, min(int(limit or 3), 7))
    return {"query": query, "total": len(scored), "results": scored[:limit], "note": DEMO_NOTICE}


def _find_point(topic_id: str) -> dict[str, Any] | None:
    target = str(topic_id or "").strip().upper()
    for point in load_points():
        if point["id"].upper() == target:
            return point
    return None


def get_office_info(topic_id: str) -> dict[str, Any]:
    """返回事务对应的模拟承办部门、地点和办公时间。"""
    point = _find_point(topic_id)
    if not point:
        return {"error": "未找到事务编号，请先调用 locate_service_topic。", "note": DEMO_NOTICE}
    return {
        "topic_id": point["id"],
        "title": point["title"],
        "department": point["department"],
        "location": point["location"],
        "office_hour": point["office_hour"],
        "note": DEMO_NOTICE,
    }


def check_material_list(topic_id: str) -> dict[str, Any]:
    """返回材料清单与常见缺漏提醒。"""
    point = _find_point(topic_id)
    if not point:
        return {"error": "未找到事务编号，请先调用 locate_service_topic。", "note": DEMO_NOTICE}
    return {
        "topic_id": point["id"],
        "title": point["title"],
        "materials": point["materials"],
        "common_gaps": [point["mistake"]],
        "note": DEMO_NOTICE,
    }


def get_process_steps(topic_id: str = "", name: str = "") -> dict[str, Any]:
    """按编号或事项名称返回分步流程；非流程类事项返回明确提示。"""
    target = str(topic_id or "").strip().upper()
    label = str(name or "").strip()
    for process in _load_processes():
        if (target and process["id"].upper() == target) or (label and label in process["name"]):
            return {
                "topic_id": process["id"],
                "name": process["name"],
                "steps": process["steps"],
                "note": DEMO_NOTICE,
            }
    return {
        "error": "该事项暂无预置分步流程；请按知识库要点给出第一步建议。",
        "topic_id": target or None,
        "note": DEMO_NOTICE,
    }


def render_service_card(payload: dict[str, Any]) -> dict[str, Any]:
    """渲染统一的事务办理卡片。"""
    required = ["topic_id", "question", "first_step", "materials", "evidence"]
    missing = [key for key in required if not payload.get(key)]
    if missing:
        return {"ok": False, "missing": missing, "error": "缺少必填字段，无法生成卡片。"}

    materials = payload["materials"]
    if isinstance(materials, list):
        materials = "、".join(str(item) for item in materials)

    markdown = "\n".join(
        [
            f"## 事务办理卡片 · {payload['topic_id']} {payload.get('title', '')}".rstrip(),
            "",
            f"**你的问题**：{payload['question']}",
            "",
            f"**第一步**：{payload['first_step']}",
            "",
            f"**需要材料**：{materials}",
            "",
        ]
        + ([f"**承办部门**：{payload['office']}（模拟）", ""] if payload.get("office") else [])
        + [
            f"**依据**：{payload['evidence']}（演示数据，以学校官方通知为准）",
            "",
            f"**下一步**：{payload.get('next_step', '告诉我你卡在哪一步')}",
            "",
        ]
    )
    return {"ok": True, "markdown": markdown, "fields": payload}
