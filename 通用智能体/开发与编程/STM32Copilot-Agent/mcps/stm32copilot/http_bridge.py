# -*- coding: utf-8 -*-
"""STM32Copilot MCP 服务器的 Streamable HTTP 适配层（第三次作业用）。

为什么需要这一层
----------------
STM32Copilot 自带的 ``mcp_server/server.py`` 只提供 stdio transport，供本地
编程客户端（Cursor / Claude Code / Cline）拉起子进程使用。Nexent 平台的远程
MCP 只接受 SSE / Streamable HTTP（见 ``nexent/backend/services/
remote_mcp_service.py:115-133``），无法直连 stdio，因此需要本适配层把同一批
工具以 HTTP 协议暴露出来。

职责边界
--------
- 只做传输转换：不复制、不修改 STM32Copilot 的任何工具实现；
- 通过 ``sys.path`` 只读引用其 ``TOOL_REGISTRY`` 与 ``dispatch``，工具行为与
  stdio 入口完全一致；
- 不改动 STM32Copilot 工作区内的任何文件（本文件位于 ModelEngine 工作区）。

运行
----
    <python> http_bridge.py

环境变量
--------
- ``STM32COPILOT_ROOT``     STM32Copilot 项目根（默认本机绝对路径，可覆盖）
- ``STM32COPILOT_MCP_HOST`` 监听地址（默认 0.0.0.0；Nexent 容器经
  ``host.docker.internal`` 访问宿主机，绑 127.0.0.1 会连不上）
- ``STM32COPILOT_MCP_PORT`` 监听端口（默认 9600；8770 落在 Windows 保留端口
  段 8728-8827 内，绑定会报 WinError 10013）
- ``STM32COPILOT_MCP_TOKEN`` 可选 Bearer token；设置后除 ``/health`` 外所有
  请求必须携带 ``Authorization: Bearer <token>``
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("STM32COPILOT_HOME", "STM32Copilot"))
SAME_DIR = Path(__file__).resolve().parent
BUNDLED_ROOT = Path(__file__).resolve().parent.parent / "tool_layer"


def _resolve_project_root() -> Path:
    """优先环境变量，其次同目录/包内工具层，最后本机 STM32Copilot 路径。

    三种部署形态：
    - AgentsHub mcps/ 目录：http_bridge.py 与 mcp_server/ 同级；
    - 提交包：工具层在 ../tool_layer/；
    - 开发工作区：回退到本机 STM32Copilot 路径。
    """
    env_root = os.environ.get("STM32COPILOT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for candidate in (SAME_DIR, BUNDLED_ROOT, DEFAULT_ROOT):
        if (candidate / "mcp_server" / "tools").is_dir():
            return candidate.resolve()
    return DEFAULT_ROOT


PROJECT_ROOT = _resolve_project_root()
_TOOLS_DIR = PROJECT_ROOT / "mcp_server" / "tools"
if not _TOOLS_DIR.is_dir():
    raise SystemExit(f"找不到 STM32Copilot 工具包：{_TOOLS_DIR}")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import (
    StreamableHTTPASGIApp,
    StreamableHTTPSessionManager,
)
from mcp.server.transport_security import TransportSecuritySettings

from mcp_server.tools import TOOL_REGISTRY, dispatch

SERVER_NAME = "stm32copilot"
SERVER_VERSION = "0.1.0"

HOST = os.environ.get("STM32COPILOT_MCP_HOST", "0.0.0.0")
PORT = int(os.environ.get("STM32COPILOT_MCP_PORT", "9600"))
TOKEN = os.environ.get("STM32COPILOT_MCP_TOKEN", "").strip()


def _build_tool_definitions() -> list[types.Tool]:
    """TOOL_REGISTRY -> mcp.types.Tool；schema 原样透传，readonly 映射为只读提示。"""
    return [
        types.Tool(
            name=name,
            description=entry["description"],
            input_schema=entry["schema"],
            annotations=types.ToolAnnotations(
                read_only_hint=bool(entry.get("readonly", False)),
            ),
        )
        for name, entry in TOOL_REGISTRY.items()
    ]


async def _on_list_tools(context, params) -> types.ListToolsResult:
    return types.ListToolsResult(tools=_build_tool_definitions())


async def _on_call_tool(context, params: types.CallToolRequestParams) -> types.CallToolResult:
    # 工具实现是同步函数，且 run_keil_build 可能跑几十秒；放到线程池避免
    # 阻塞事件循环（stdio 入口是单客户端，不存在这个问题，故不改动它）。
    try:
        result = await anyio.to_thread.run_sync(dispatch, params.name, params.arguments or {})
    except Exception as exc:  # noqa: BLE001 - 协议层兜底，避免拖垮整个 HTTP 会话
        payload = {
            "ok": False,
            "error_code": "UNEXPECTED_SERVER_ERROR",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
            is_error=True,
        )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False, default=str))],
        is_error=False,
    )


def _build_server() -> Server:
    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
    )


session_manager = StreamableHTTPSessionManager(
    app=_build_server(),
    stateless=True,
    json_response=False,
    security_settings=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        # Nexent 后端在容器内，经 host.docker.internal 访问宿主机；本地冒烟用
        # 127.0.0.1 / localhost。端口通配，避免端口变化后 Host 校验失败。
        allowed_hosts=["127.0.0.1:*", "localhost:*", "host.docker.internal:*"],
        allowed_origins=[],
    ),
)


async def _health(request):
    return JSONResponse(
        {
            "ok": True,
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "tools": len(TOOL_REGISTRY),
            "transport": "streamable-http",
        }
    )


@asynccontextmanager
async def _lifespan(app):
    async with session_manager.run():
        yield


class _BearerAuth:
    """可选 Bearer token 校验；TOKEN 为空时完全放行（本机开发默认）。"""

    def __init__(self, app, token: str):
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.token:
            await self.app(scope, receive, send)
            return
        if scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if headers.get(b"authorization", b"").decode("latin-1") != f"Bearer {self.token}":
            await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)
            return
        await self.app(scope, receive, send)


app = Starlette(
    routes=[
        Route("/health", _health),
        Mount("/mcp", app=StreamableHTTPASGIApp(session_manager)),
    ],
    lifespan=_lifespan,
)
app = _BearerAuth(app, TOKEN)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
