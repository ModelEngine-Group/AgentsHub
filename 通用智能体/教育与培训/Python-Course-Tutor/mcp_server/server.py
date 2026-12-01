#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python 课程知识库 MCP 服务（零第三方依赖，仅 Python 标准库）。

传输与协议版本
--------------
  * stdio           —— 逐行 UTF-8 JSON-RPC，协商 2024-11-05 起各版本
  * Streamable HTTP —— POST /mcp，该传输自 2025-03-26 起，支持版本协商

版本协商（对齐 Nexent 平台 mcp SDK）：
  平台客户端 LATEST_PROTOCOL_VERSION = "2025-11-25"，
  SUPPORTED = 2024-11-05 / 2025-03-26 / 2025-06-18 / 2025-11-25。
  客户端 initialize 携带自选版本，服务端若支持则回显该版本，否则回退到
  DEFAULT_NEGOTIATED_VERSION（2025-03-26）。**不再固定返回 2024-11-05**。

工具（全部带 sources 来源）：
  search_course_kb(query, top_k) / get_course_doc(doc_id) / list_course_topics()

用法：
  python server.py --transport stdio
  python server.py --transport http --host 0.0.0.0 --port 8765
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb_retrieval import KnowledgeBase  # noqa: E402

SERVER_NAME = "python-course-kb"
SERVER_VERSION = "1.1.0"

# 与平台容器 mcp/shared/version.py 保持一致
SUPPORTED_PROTOCOL_VERSIONS = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]
DEFAULT_NEGOTIATED_VERSION = "2025-03-26"  # Streamable HTTP 的起始版本
HTTP_SESSION_ID = str(uuid.uuid4())

KB = KnowledgeBase()

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_course_kb",
        "description": (
            "检索『Python 程序设计』课程知识库。回答课程概念、语法、报错与调试问题时必须先调用本工具。"
            "返回命中章节原文片段，并在 sources 中给出文档编号、章节、知识库相对路径及稳定官方文档来源 URL。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "学生的问题或课程关键词（中英文均可），必填且非空"},
                "top_k": {"type": "integer", "description": "返回条数，1-5，默认 3", "default": 3, "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_course_doc",
        "description": "按文档编号（KB-01 ~ KB-06）读取课程知识库某篇完整原文，返回全文与来源。",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string", "description": "文档编号，格式 KB-xx，如 KB-03"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_course_topics",
        "description": "列出课程知识库收录的全部主题、文档编号、标题与稳定来源。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}
_DOC_ID_RE = re.compile(r"^KB-\d{2}$")


# ---------------- 协议辅助 ----------------
def negotiate_protocol(requested: Any) -> str:
    """客户端请求版本受支持则回显；否则回退到 Streamable HTTP 起始版本。"""
    return requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_NEGOTIATED_VERSION


def _result(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def validate_message(msg: Any) -> str | None:
    """JSON-RPC 2.0 合法性检查，返回错误描述；合法返回 None。"""
    if not isinstance(msg, dict):
        return "Request must be a JSON object (batch requests are not supported)"
    if msg.get("jsonrpc") != "2.0":
        return "Invalid or missing 'jsonrpc' field, must be '2.0'"
    method = msg.get("method")
    if not isinstance(method, str) or not method:
        return "Invalid or missing 'method' field, must be a non-empty string"
    if "id" in msg:
        rid = msg["id"]
        if isinstance(rid, bool) or rid is None or not isinstance(rid, (str, int, float)):
            return "Invalid 'id' field type"
    if "params" in msg and msg["params"] is not None and not isinstance(msg["params"], (dict, list)):
        return "Invalid 'params' field type, must be object or array"
    return None


def validate_tool_arguments(name: str, args: Any) -> str | None:
    """工具参数校验，返回错误描述；合法返回 None。"""
    if not isinstance(args, dict):
        return "arguments must be an object"
    if name == "search_course_kb":
        q = args.get("query")
        if not isinstance(q, str) or not q.strip():
            return "query is required and must be a non-empty string"
        if len(q) > 500:
            return "query is too long (max 500 characters)"
        if "top_k" in args:
            tk = args["top_k"]
            if isinstance(tk, bool) or not isinstance(tk, int) or not (1 <= tk <= 5):
                return "top_k must be an integer between 1 and 5"
        for k in args:
            if k not in ("query", "top_k"):
                return f"unexpected argument: {k}"
    elif name == "get_course_doc":
        did = args.get("doc_id")
        if not isinstance(did, str) or not _DOC_ID_RE.match(did):
            return "doc_id is required and must match KB-xx (e.g. KB-03)"
        for k in args:
            if k != "doc_id":
                return f"unexpected argument: {k}"
    elif name == "list_course_topics":
        for k in args:
            return f"list_course_topics takes no arguments, got: {k}"
    return None


# ---------------- 工具执行 ----------------
def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    problem = validate_tool_arguments(name, args)
    if problem:
        return {
            "content": [{"type": "text", "text": f"参数校验失败：{problem}"}],
            "structuredContent": {"error": "invalid_arguments", "detail": problem},
            "isError": True,
        }

    if name == "search_course_kb":
        payload = KB.search(args["query"].strip(), int(args.get("top_k", 3)))
        if not payload["hits"]:
            text = (
                f"课程知识库中未检索到与「{payload['query']}」相关的内容。"
                "请如实告知学生该问题超出当前课程知识库范围，不要编造答案。"
            )
        else:
            lines = [f"检索到 {payload['returned']} 条课程资料（共索引 {payload['total_passages']} 个章节）："]
            for i, h in enumerate(payload["hits"], 1):
                lines.append(
                    f"\n[{i}] {h['doc_id']} 《{h['title']}》— {h['section']} (score={h['score']})\n"
                    f"原文片段：{h['snippet']}\n"
                    f"来源文件：{h['sources'][0]['source_file']}\n"
                    f"稳定参考：{', '.join(h['sources'][0]['references'])}\n"
                    f"资料性质：{h['sources'][0]['origin']}（本项目原创）"
                )
            text = "\n".join(lines)
    elif name == "get_course_doc":
        payload = KB.get_doc(args["doc_id"])
        text = (
            payload["content"]
            if payload["found"]
            else f"未找到文档 {payload['doc_id']}，可用编号：{', '.join(payload['available'])}"
        )
    else:  # list_course_topics
        payload = KB.list_topics()
        text = "\n".join(
            f"{t['doc_id']} | {t['topic']} | {t['title']} | {t['source_file']}"
            for t in payload["topics"]
        )
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": payload,
        "isError": False,
    }


def handle_message(msg: Any) -> dict[str, Any] | None:
    """处理单条 JSON-RPC；notification（无 id）返回 None。"""
    problem = validate_message(msg)
    if problem:
        rid = msg.get("id") if isinstance(msg, dict) else None
        return _error(rid, -32600, f"Invalid Request: {problem}")

    method = msg["method"]
    msg_id = msg.get("id")
    params = msg.get("params") or {}
    is_notification = "id" not in msg

    if method == "initialize":
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        return _result(
            msg_id,
            {
                "protocolVersion": negotiate_protocol(requested),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "回答 Python 程序设计课程问题时必须先调用 search_course_kb 检索课程知识库，"
                    "并在答案末尾列出 sources 中的官方文档链接。检索无命中时须明确说明超出课程范围。"
                ),
            },
        )
    if method.startswith("notifications/"):
        return None  # 通知不应回复
    if method == "tools/list":
        return _result(msg_id, {"tools": TOOLS})
    if method == "tools/call":
        if not isinstance(params, dict):
            return _error(msg_id, -32602, "Invalid params: tools/call params must be an object")
        name = params.get("name")
        if not isinstance(name, str) or name not in TOOL_NAMES:
            return _error(msg_id, -32602, f"Invalid params: unknown tool '{name}'", {"available": sorted(TOOL_NAMES)})
        return _result(msg_id, _call_tool(name, params.get("arguments") or {}))
    if method == "ping":
        return _result(msg_id, {})
    if is_notification:
        return None
    return _error(msg_id, -32601, f"Method not found: {method}")


def process_bytes(raw: bytes) -> dict[str, Any] | None:
    """从原始字节解析 JSON-RPC；解析失败返回标准 parse error。"""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _error(None, -32700, "Parse error: input is not valid UTF-8")
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as exc:
        return _error(None, -32700, "Parse error: invalid JSON", {"detail": exc.msg})
    return handle_message(msg)


# ---------------- stdio 传输 ----------------
def _write_stdout(resp: dict[str, Any]) -> None:
    sys.stdout.buffer.write(json.dumps(resp, ensure_ascii=False).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def run_stdio() -> None:
    """逐行读取 UTF-8 字节流（不依赖平台默认编码），逐行回写 UTF-8。"""
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        resp = process_bytes(raw)
        if resp is not None:
            _write_stdout(resp)


# ---------------- Streamable HTTP 传输 ----------------
class MCPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[mcp] " + (fmt % args) + "\n")

    def _send(self, obj: Any, status: int = 200, extra_headers: dict[str, str] | None = None, sse: bool = False) -> None:
        payload = json.dumps(obj, ensure_ascii=False)
        if sse:
            body = f"event: message\ndata: {payload}\n\n".encode("utf-8")
            ctype = "text/event-stream; charset=utf-8"
        else:
            body = payload.encode("utf-8")
            ctype = "application/json"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if sse:
            self.send_header("Cache-Control", "no-cache")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/mcp":
            self._send({"error": "not_found", "path": self.path}, 404)
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"

        # 客户端后续请求携带的协议版本头：不在支持列表则明确拒绝
        req_version = self.headers.get("mcp-protocol-version")
        if req_version and req_version not in SUPPORTED_PROTOCOL_VERSIONS:
            self._send(_error(None, -32600, f"Unsupported MCP-Protocol-Version: {req_version}"), 400)
            return

        msg_for_check = None
        try:
            msg_for_check = json.loads(raw.decode("utf-8"))
        except Exception:
            pass
        is_init = isinstance(msg_for_check, dict) and msg_for_check.get("method") == "initialize"
        supplied_session = self.headers.get("mcp-session-id")
        if supplied_session and supplied_session != HTTP_SESSION_ID:
            self._send(_error(None, -32600, "Invalid or expired Mcp-Session-Id"), 404)
            return

        resp = process_bytes(raw)
        if resp is None:  # notification -> 202，无响应体
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        accept = self.headers.get("Accept", "")
        # 平台客户端发送 "application/json, text/event-stream"：优先返回 JSON；
        # 仅当客户端明确只要 SSE 时才走事件流。
        wants_sse = "text/event-stream" in accept and "application/json" not in accept
        extra = {"Mcp-Session-Id": HTTP_SESSION_ID} if is_init else None
        self._send(resp, 200, extra_headers=extra, sse=wants_sse)

    def do_DELETE(self) -> None:
        """会话终止：MCP Streamable HTTP 客户端关闭时发 DELETE /mcp（平台 SDK 会调用）。"""
        if self.path.rstrip("/") == "/mcp":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self._send({"error": "not_found"}, 404)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send(
                {
                    "status": "ok",
                    "server": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "supportedProtocolVersions": SUPPORTED_PROTOCOL_VERSIONS,
                    "defaultNegotiatedVersion": DEFAULT_NEGOTIATED_VERSION,
                    "tools": sorted(TOOL_NAMES),
                    "indexed_passages": len(KB.passages),
                    "documents": len(KB.docs),
                }
            )
        else:
            self._send({"error": "use POST /mcp"}, 405)


def run_http(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), MCPHandler)
    print(f"[mcp] {SERVER_NAME} listening on http://{host}:{port}/mcp", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Python 课程知识库 MCP 服务")
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.transport == "stdio":
        run_stdio()
    else:
        run_http(a.host, a.port)


if __name__ == "__main__":
    main()
