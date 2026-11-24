#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
平台真实 MCP 客户端兼容性验证。

在 nexent-runtime 容器内执行，使用平台自带的 mcp / fastmcp SDK，
通过 streamable-http 连接课程 MCP 服务，完整走：
  streamablehttp_client -> ClientSession.initialize() -> list_tools()
  -> call_tool() -> 三轮课程问答检索 + 一次无关问题

这不是自写客户端：ClientSession.initialize() 会发送 LATEST_PROTOCOL_VERSION
并校验服务端返回版本，与平台 agent 侧 get_remote_mcp_server_list -> mcp_host 的链路一致。
"""
import asyncio
import json
import sys

URL = "http://host.docker.internal:8765/mcp"

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"test": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return ok


async def main():
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    import mcp.types as types

    check("P0 平台 SDK LATEST_PROTOCOL_VERSION", types.LATEST_PROTOCOL_VERSION == "2025-11-25",
          f"实际 {types.LATEST_PROTOCOL_VERSION}")

    async with streamablehttp_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            check("P1 平台 ClientSession.initialize 握手成功", init.serverInfo.name == "python-course-kb",
                  f"server={init.serverInfo.name} v{init.serverInfo.version} 协商版本={init.protocolVersion}")
            check("P2 协商版本为平台支持的新版（非 2024-11-05）",
                  init.protocolVersion in ("2025-03-26", "2025-06-18", "2025-11-25"),
                  f"protocolVersion={init.protocolVersion}")

            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            check("P3 平台客户端列出 3 个工具", set(names) == {"search_course_kb", "get_course_doc", "list_course_topics"},
                  f"{names}")

            # 三轮课程问答检索（平台客户端真实 call_tool）
            cases = [
                ("Q1 input 类型转换", {"query": "input() 读进来的数字为什么不能加 1", "top_k": 2}, "KB-01"),
                ("Q2 默认参数陷阱", {"query": "函数默认参数写成 buf=[] 为什么第二次还有上次数据", "top_k": 2}, "KB-03"),
                ("Q3 异常与文件", {"query": "int('abc') 报 ValueError 怎么捕获，为什么用 with open", "top_k": 2}, "KB-05"),
            ]
            for label, args, expect in cases:
                r = await session.call_tool("search_course_kb", args)
                text = "\n".join(getattr(c, "text", "") for c in r.content)
                data = getattr(r, "structuredContent", None) or {}
                hits = data.get("hits", [])
                ok = bool(hits) and hits[0]["doc_id"] == expect and bool(hits[0]["sources"][0]["references"])
                check(f"P4 {label}", ok,
                      f"top1={hits[0]['doc_id'] if hits else 'N/A'} 期望={expect} 带来源={bool(hits and hits[0]['sources'])}")
                check(f"P4b {label} 文本含官方来源", "https://docs.python.org" in text or "https://peps.python.org" in text)

            # 一次无关问题（范围外兜底）
            r = await session.call_tool("search_course_kb", {"query": "量子拓扑绝缘体超导比特", "top_k": 3})
            data = getattr(r, "structuredContent", None) or {}
            check("P5 无关问题检索返回空结果（不编造）", data.get("hits") == [],
                  f"returned={data.get('returned')}")
            text = "\n".join(getattr(c, "text", "") for c in r.content)
            check("P5b 无关问题文本明确说明范围外", "超出" in text or "未检索到" in text)

            # 工具参数校验：平台客户端传空 query，应返回 isError
            try:
                bad = await session.call_tool("search_course_kb", {"query": ""})
                check("P6 非法参数被服务拒绝（isError）", bool(getattr(bad, "isError", False)),
                      f"isError={getattr(bad, 'isError', None)}")
            except Exception as exc:
                check("P6 非法参数被拒绝", True, f"客户端侧异常: {type(exc).__name__}")

            # get_course_doc / list_course_topics 也走平台客户端
            doc = await session.call_tool("get_course_doc", {"doc_id": "KB-06"})
            check("P7 平台客户端取全文", "IndentationError" in "\n".join(getattr(c, "text", "") for c in doc.content))
            topics = await session.call_tool("list_course_topics", {})
            d = getattr(topics, "structuredContent", None) or {}
            check("P8 平台客户端列出 6 个主题", d.get("document_count") == 6, f"实际 {d.get('document_count')}")

    passed = sum(1 for x in RESULTS if x["status"] == "PASS")
    failed = [x for x in RESULTS if x["status"] == "FAIL"]
    out = {"client": "platform mcp SDK (nexent-runtime container)", "url": URL,
           "total": len(RESULTS), "passed": passed, "failed": len(failed), "results": RESULTS}
    with open("/tmp/platform_client_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n===== 平台客户端汇总: {passed}/{len(RESULTS)} PASS, {len(failed)} FAIL =====", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
