#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仅做平台正式导出（不重建智能体），供补绑模型后重新导出使用。"""
import asyncio, json, os, sys
sys.path.insert(0, "/opt/backend")
os.chdir("/opt/backend")


async def main():
    from management.services.agent.transfer import export_agent_dict_for_repository_impl
    agent_id = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    data = await export_agent_dict_for_repository_impl(
        agent_id=agent_id, tenant_id="tenant_id", user_id="user_id", version_no=0)
    a = list(data["agent_info"].values())[0]
    print("EXPORT ok | agent_id=", data.get("agent_id"))
    print("  name=", a.get("name"), "| display=", a.get("display_name"))
    print("  skill_names=", a.get("skill_names"))
    print("  model_names=", a.get("model_names"), "| model_ids=", a.get("model_ids"))
    print("  tools=", [t.get("name") for t in a.get("tools", [])])
    print("  mcp_info=", [m.get("mcp_server_name") for m in data.get("mcp_info", [])])
    with open("/tmp/course_agent_export.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


asyncio.run(main())
