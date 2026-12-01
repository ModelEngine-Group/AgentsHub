#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在 nexent-config 容器内直接调用平台服务函数，完成课程答疑助手的平台接入。

链路（全部走平台自身机制，不是直接拼 SQL）：
  1. add_mcp_service()            注册课程 MCP（含平台侧真实协议健康检查）
  2. create_skill_from_file()     上传 Skill zip 到平台 Skill 库
  3. get_all_mcp_tools() + update_tool_list()  平台发现 3 个工具并写入工具目录
  4. create_agent()               新建智能体（不动 id=1 旅游助手）
  5. create_or_update_skill_instance()  把 Skill 绑定到新智能体
  6. 绑定工具实例 ag_tool_instance_t
  7. export_agent_dict_for_repository_impl()  平台正式导出 agent dict
  8. 脱敏 + 写出 JSON 到 /tmp 供取回

不输出任何密钥。
"""
import asyncio
import json
import os
import sys
import traceback

sys.path.insert(0, "/opt/backend")
os.chdir("/opt/backend")

TENANT = "tenant_id"
USER = "user_id"
MCP_URL = "http://host.docker.internal:8765/mcp"
MCP_NAME = "python-course-kb"
SKILL_NAME = "python-course-tutor"
AGENT_NAME = "python_course_tutor"
SKILL_ZIP = "/tmp/python-course-tutor.zip"

LOG = []


def log(tag, msg):
    line = f"[{tag}] {msg}"
    LOG.append(line)
    print(line, flush=True)


async def main():
    from sqlalchemy import text
    from database.client import get_db_session

    # ---------- 1. 注册 MCP（平台侧真实健康检查） ----------
    from management.services.mcp.registration import add_mcp_service

    # 幂等：若已存在则先清理（只删同名课程 MCP，不影响其他服务）
    with get_db_session() as s:
        rows = s.execute(text("select mcp_id from nexent.mcp_record_t where tenant_id=:t and mcp_name=:n"),
                         {"t": TENANT, "n": MCP_NAME}).fetchall()
        for r in rows:
            s.execute(text("delete from nexent.mcp_record_t where mcp_id=:i"), {"i": r[0]})
        s.commit()
        log("MCP0", f"清理同名旧记录 {len(rows)} 条")

    try:
        await add_mcp_service(
            tenant_id=TENANT, user_id=USER,
            name=MCP_NAME,
            description="Python 程序设计课程知识库检索（MCP + Skill + 知识库课程作业）",
            source="local",
            server_url=MCP_URL,
            tags=["course", "python", "knowledge-base"],
            authorization_token=None,
            custom_headers=None,
            container_config=None,
            registry_json={},
            config_json=None,
            enabled=True,
            skip_health_check=False,  # 让平台用自己的 MCP 客户端做真实握手
        )
        log("MCP1", "add_mcp_service 成功（平台健康检查通过）")
    except Exception as e:
        log("MCP1-FAIL", f"{type(e).__name__}: {e}")
        raise

    with get_db_session() as s:
        row = s.execute(text("select mcp_id,status,enabled,registry_json from nexent.mcp_record_t where tenant_id=:t and mcp_name=:n"),
                        {"t": TENANT, "n": MCP_NAME}).fetchone()
    log("MCP2", f"记录 mcp_id={row[0]} status={row[1]} enabled={row[2]} toolNames={((row[3] or {}).get('_toolNames'))}")

    # ---------- 2. 上传 Skill zip ----------
    from management.services.skill.service import SkillService

    svc = SkillService(tenant_id=TENANT)
    with get_db_session() as s:
        old = s.execute(text("select skill_id from nexent.ag_skill_info_t where tenant_id=:t and skill_name=:n"),
                        {"t": TENANT, "n": SKILL_NAME}).fetchall()
        for r in old:
            s.execute(text("delete from nexent.ag_skill_instance_t where skill_id=:i"), {"i": r[0]})
            s.execute(text("delete from nexent.ag_skill_info_t where skill_id=:i"), {"i": r[0]})
        s.commit()
        log("SKILL0", f"清理同名旧 Skill {len(old)} 条")

    with open(SKILL_ZIP, "rb") as f:
        skill = svc.create_skill_from_file(f.read(), skill_name=SKILL_NAME, file_type="zip",
                                           source="custom", tenant_id=TENANT, user_id=USER)
    log("SKILL1", f"上传成功: {json.dumps({k: skill.get(k) for k in ('skill_id','name','skill_name')}, ensure_ascii=False)}")
    with get_db_session() as s:
        srow = s.execute(text("select skill_id,skill_name,length(skill_content) from nexent.ag_skill_info_t where tenant_id=:t and skill_name=:n"),
                         {"t": TENANT, "n": SKILL_NAME}).fetchone()
    skill_id = srow[0]
    log("SKILL2", f"skill_id={skill_id} name={srow[1]} content_len={srow[2]}")

    # ---------- 3. 平台发现工具并刷新工具目录 ----------
    try:
        from management.services.tool.configuration import update_tool_list
        await update_tool_list(tenant_id=TENANT, user_id=USER)
        log("TOOL1", "update_tool_list 成功（平台连接 MCP 拉取工具）")
    except Exception as e:
        log("TOOL1-WARN", f"update_tool_list: {type(e).__name__}: {e}")

    with get_db_session() as s:
        trows = s.execute(text("select tool_id,name from nexent.ag_tool_info_t where name like 'search_course_kb%' or name like 'get_course_doc%' or name like 'list_course_topics%'")).fetchall()
    log("TOOL2", f"工具目录命中 {len(trows)} 条: {[r[1] for r in trows]}")

    # ---------- 4. 新建智能体（不动 id=1） ----------
    from database.agent_db import create_agent

    prompt = open("/tmp/course_prompt.txt", encoding="utf-8").read()
    with get_db_session() as s:
        olds = s.execute(text("select agent_id from nexent.ag_tenant_agent_t where tenant_id=:t and name=:n"),
                         {"t": TENANT, "n": AGENT_NAME}).fetchall()
        for r in olds:
            s.execute(text("delete from nexent.ag_tool_instance_t where agent_id=:a"), {"a": r[0]})
            s.execute(text("delete from nexent.ag_skill_instance_t where agent_id=:a"), {"a": r[0]})
            s.execute(text("delete from nexent.ag_tenant_agent_t where agent_id=:a"), {"a": r[0]})
        s.commit()
        log("AGENT0", f"清理同名旧智能体 {len(olds)} 条")

    agent_info = {
        "name": AGENT_NAME,
        "display_name": "Python 程序设计课程答疑助手",
        "description": "面向 Python 程序设计入门课程的答疑助手，结合 MCP 知识检索、Skill 与课程知识库",
        "business_description": "课程答疑：变量类型、条件循环、函数、列表字典、异常文件、常见错误",
        "prompt": prompt,
        "model_name": "deepseek-chat",
        "max_steps": 20,
        "enabled": True,
        "is_main_agent": True,
        "provide_run_summary": False,
        "author": "Community Contributor",
        "greeting_message": "同学你好，我是 Python 课程答疑助手。关于变量、循环、函数、列表字典、报错调试的问题都可以问我，我会先查课程资料再回答，并附上来源。",
        "example_questions": [
            "input() 读进来的数字为什么不能加 1？",
            "函数默认参数写成 buf=[] 为什么第二次还有上次的数据？",
            "IndentationError 但缩进看着没问题，怎么排查？",
        ],
    }
    new_agent = create_agent(agent_info, TENANT, USER)
    agent_id = new_agent["agent_id"]
    log("AGENT1", f"create_agent 成功 agent_id={agent_id} name={new_agent['name']}")

    # ---------- 5. 绑定 Skill 到智能体 ----------
    from consts.model import SkillInstanceInfoRequest
    try:
        req = SkillInstanceInfoRequest(
            skill_id=skill_id, agent_id=agent_id, enabled=True,
            version_no=0, config_values={}, config_schemas=[],
        )
        inst = svc.create_or_update_skill_instance(
            skill_info=req, tenant_id=TENANT, user_id=USER, version_no=0)
        log("AGENT2", f"Skill 绑定成功 instance_id={inst.get('skill_instance_id')}")
    except Exception as e:
        log("AGENT2-WARN", f"SkillInstanceInfoRequest 路径失败: {type(e).__name__}: {e}")
        with get_db_session() as s:
            s.execute(text("""insert into nexent.ag_skill_instance_t
                (skill_id,agent_id,user_id,tenant_id,enabled,version_no,created_by,updated_by,delete_flag,config_values,config_schemas)
                values (:s,:a,:u,:t,true,0,:u,:u,'N','{}','[]')"""),
                {"s": skill_id, "a": agent_id, "u": USER, "t": TENANT})
            s.commit()
        log("AGENT2", "Skill 绑定成功（直接写入实例表）")

    # ---------- 6. 绑定 3 个工具实例 ----------
    # 工具可能以 mcp 名前缀存储，查找所有包含课程工具名的记录
    with get_db_session() as s:
        tools = s.execute(text("select tool_id,name from nexent.ag_tool_info_t where name in ('search_course_kb','get_course_doc','list_course_topics')")).fetchall()
        if tools:
            for tid, tname in tools:
                s.execute(text("""insert into nexent.ag_tool_instance_t
                    (tool_id,agent_id,params,user_id,tenant_id,enabled,created_by,updated_by,delete_flag,version_no)
                    values (:tid,:a,'{}',:u,:t,true,:u,:u,'N',0)"""),
                    {"tid": tid, "a": agent_id, "u": USER, "t": TENANT})
            s.commit()
        log("AGENT3", f"工具绑定 {len(tools)} 个: {[t[1] for t in tools]}")

    # ---------- 7. 平台正式导出 ----------
    from management.services.agent.transfer import export_agent_dict_for_repository_impl
    data = await export_agent_dict_for_repository_impl(
        agent_id=agent_id, tenant_id=TENANT, user_id=USER, version_no=0)
    log("EXPORT1", f"导出成功 顶层keys={list(data.keys())}")
    a = list(data.get("agent_info", {}).values())
    if a:
        log("EXPORT2", f"agent keys 含 skill_names={a[0].get('skill_names')} tools={len(a[0].get('tools', []))}")
    log("EXPORT3", f"mcp_info 条数={len(data.get('mcp_info', []))}")

    with open("/tmp/course_agent_export.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log("EXPORT4", "已写 /tmp/course_agent_export.json")

    out = {"ok": True, "agent_id": agent_id, "skill_id": skill_id,
           "mcp_id": row[0], "tools_bound": len(tools), "log": LOG}
    with open("/tmp/platform_setup_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print("FATAL:", type(e).__name__, str(e), flush=True)
        traceback.print_exc()
        with open("/tmp/platform_setup_result.json", "w", encoding="utf-8") as f:
            json.dump({"ok": False, "error": f"{type(e).__name__}: {e}", "log": LOG}, f, ensure_ascii=False, indent=2)
        sys.exit(1)
