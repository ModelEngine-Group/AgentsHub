# -*- coding: utf-8 -*-
"""STM32Copilot MCP 服务器：标准 MCP 协议适配层（stdio transport）。

职责边界（纯协议适配，不含业务逻辑）：
- list_tools：把 mcp_server/tools/__init__.py 的 TOOL_REGISTRY 原样暴露为
  mcp.types.Tool；schema 已经是标准 JSON Schema dict，不做任何转换。
- call_tool：直接转发给 dispatch()，把返回的 dict 序列化成 TextContent。
  dispatch() 已处理未知工具（UNKNOWN_TOOL）与参数不匹配（BAD_ARGUMENTS），
  本层不重复实现错误判断，避免两层错误处理不一致。

运行方式（本地编程客户端 Cursor / Claude Code / Cline 的 MCP 配置指向一条命令）：
    <项目>/.venv/Scripts/python.exe <项目>/mcp_server/server.py
协议通道为 stdio：stdout 只允许输出 MCP 协议帧，本文件禁止任何 print。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 以脚本方式直接运行（python mcp_server/server.py）时 sys.path[0] 是 mcp_server/
# 目录，无法按包名导入 mcp_server.tools；注入项目根保证客户端一条命令即可拉起。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import anyio

from mcp import types
from mcp.server import InitializationOptions, NotificationOptions
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from mcp_server.tools import TOOL_REGISTRY, dispatch

SERVER_NAME = "stm32copilot"
SERVER_VERSION = "0.1.0"


def _build_tool_definitions() -> list[types.Tool]:
    """TOOL_REGISTRY -> mcp.types.Tool 列表。

    readonly 元数据映射为 MCP 协议层的 annotations.readOnlyHint 只读提示
    （供客户端展示与权限分级参考，不改变工具实际行为）。
    """
    tools: list[types.Tool] = []
    for name, entry in TOOL_REGISTRY.items():
        tools.append(types.Tool(
            name=name,
            description=entry["description"],
            input_schema=entry["schema"],  # 已是标准 JSON Schema dict，原样透传
            annotations=types.ToolAnnotations(
                read_only_hint=bool(entry.get("readonly", False)),
            ),
        ))
    return tools


def _result_to_text(result: dict) -> str:
    """工具返回 dict -> JSON 文本。default=str 兜底意外类型（如 Path）。"""
    return json.dumps(result, ensure_ascii=False, default=str)


async def _on_list_tools(context, params) -> types.ListToolsResult:
    # SDK 2.x 回调签名：(ServerRequestContext, PaginatedRequestParams | None)
    return types.ListToolsResult(tools=_build_tool_definitions())


async def _on_call_tool(context, params: types.CallToolRequestParams) -> types.CallToolResult:
    # SDK 2.x 回调签名：(ServerRequestContext, CallToolRequestParams)
    # project_root 等参数全部由客户端在 arguments 里传入，服务端不做自动发现。
    try:
        result = dispatch(params.name, params.arguments or {})
    except Exception as exc:
        # 兜底：工具内部抛出 dispatch 未转换为结构化 dict 的意外异常时，
        # 转成 MCP 错误响应（isError=True），不让一次调用拖垮整个 stdio 会话。
        payload = {"ok": False, "error_code": "UNEXPECTED_SERVER_ERROR",
                   "reason": f"{type(exc).__name__}: {exc}"}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=_result_to_text(payload))],
            is_error=True,
        )
    # dispatch 的结构化返回（含 ok=False 的业务错误，如 UNKNOWN_TOOL /
    # BAD_ARGUMENTS）属于工具正常执行结果，保持 isError=False，与直接调用
    # dispatch 的语义一致；错误语义由客户端读 payload 里的 ok / error_code。
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_result_to_text(result))],
        is_error=False,
    )


def main() -> None:
    # SDK 2.x：低层 Server 的能力回调在构造时以参数形式注册
    # （2.3.0 已移除 1.x 的 @server.list_tools() 装饰器风格）。
    server = Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
    )
    # 能力通告：只声明实际实现的 tools 能力（get_capabilities 按 on_* 回调
    # 是否存在自动推导），不声明 resources / prompts 等未实现的能力。
    capabilities = server.get_capabilities(
        notification_options=NotificationOptions(),
        experimental_capabilities={},
    )

    async def _run() -> None:
        # stdio transport：本地编程客户端的标准接入方式，不监听网络端口。
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name=SERVER_NAME,
                    server_version=SERVER_VERSION,
                    capabilities=capabilities,
                ),
            )

    anyio.run(_run)


if __name__ == "__main__":
    main()
