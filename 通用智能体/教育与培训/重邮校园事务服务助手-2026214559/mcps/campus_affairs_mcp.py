#!/usr/bin/env python3
"""重邮校园事务服务助手 MCP 服务外壳。

离线自检：python campus_affairs_mcp.py --selftest
HTTP 服务：python campus_affairs_mcp.py --transport http --port 8771
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from campus_affairs_engine import (  # noqa: E402
    check_material_list,
    get_office_info,
    get_process_steps,
    load_points,
    locate_service_topic,
    render_service_card,
)

TOOLS = {
    "locate_service_topic": locate_service_topic,
    "get_office_info": get_office_info,
    "check_material_list": check_material_list,
    "get_process_steps": get_process_steps,
    "render_service_card": render_service_card,
}


def selftest() -> int:
    checks: list[dict[str, object]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(condition), "detail": detail})

    points = load_points()
    check("knowledge_index_not_empty", len(points) >= 30, f"points={len(points)}")
    check("knowledge_ids_unique", len({p["id"] for p in points}) == len(points))

    located = locate_service_topic("校园卡 丢失 补办")
    check("locate_known_topic", located["results"][0]["id"] == "XY-04-02", str(located["results"][:1]))
    unknown = locate_service_topic("量子物理 黑洞 熵")
    check("locate_handles_unknown", unknown["total"] == 0)

    office = get_office_info("XY-04-02")
    check("office_info_is_demo", "演示数据" in office["note"] and "模拟" in office["department"])
    check("office_info_bad_id", "error" in get_office_info("XY-99-99"))

    materials = check_material_list("XY-05-01")
    check("material_list_nonempty", len(materials["materials"]) >= 2)

    process = get_process_steps(topic_id="XY-05-01")
    check("process_steps", len(process["steps"]) >= 3)
    by_name = get_process_steps(name="校园卡")
    check("process_by_name", by_name["topic_id"] == "XY-04-02")
    check("process_missing", "error" in get_process_steps(topic_id="XY-01-01"))

    card = render_service_card({
        "topic_id": "XY-04-02", "title": "校园卡挂失补办", "question": "卡丢了",
        "first_step": "先挂失", "materials": ["学号", "挂失记录"],
        "evidence": "第4章校园生活服务，第109页", "next_step": "继续查看流程",
    })
    check("render_card_ok", card["ok"] and "以学校官方通知为准" in card["markdown"])
    check("render_card_requires_fields", not render_service_card({})["ok"])

    passed = sum(1 for item in checks if item["ok"])
    print(json.dumps({"passed": passed, "total": len(checks), "checks": checks}, ensure_ascii=False, indent=2))
    return 0 if passed == len(checks) else 1


def build_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("启动 MCP 服务需要安装 mcp 依赖：pip install -r requirements.txt") from exc

    mcp = FastMCP("cqupt-campus-affairs")

    @mcp.tool()
    def locate_service_topic_tool(query: str, limit: int = 3) -> dict:
        """按关键词定位校园事务编号 XY-xx-xx。"""
        return TOOLS["locate_service_topic"](query, limit)

    @mcp.tool()
    def get_office_info_tool(topic_id: str) -> dict:
        """查询模拟承办部门、地点与办公时间。"""
        return TOOLS["get_office_info"](topic_id)

    @mcp.tool()
    def check_material_list_tool(topic_id: str) -> dict:
        """返回办事材料清单与常见缺漏提醒。"""
        return TOOLS["check_material_list"](topic_id)

    @mcp.tool()
    def get_process_steps_tool(topic_id: str = "", name: str = "") -> dict:
        """返回常见事项的分步办理流程。"""
        return TOOLS["get_process_steps"](topic_id, name)

    @mcp.tool()
    def render_service_card_tool(payload: dict) -> dict:
        """渲染统一的事务办理卡片。"""
        return TOOLS["render_service_card"](payload)

    return mcp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    mcp = build_server()
    if args.transport == "http":
        try:
            mcp.settings.host = "0.0.0.0"
            mcp.settings.port = args.port
        except AttributeError:
            pass
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
