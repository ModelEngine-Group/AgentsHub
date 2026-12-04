# -*- coding: utf-8 -*-
"""Nexent 平台验收脚本：发一条对话，解析 SSE，汇总子智能体与工具调用证据。

用法：
    <python> run_eval.py "问题文本" [--agent 8] [--out result.json]

环境变量：NEXENT_BASE / NEXENT_EMAIL / NEXENT_PASSWORD（同 create_agents.py）
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.environ.get("NEXENT_BASE", "http://127.0.0.1:3000")
EMAIL = os.environ.get("NEXENT_EMAIL", "dev@nexent.com")
PASSWORD = os.environ.get("NEXENT_PASSWORD", "Nexent@123")
BRIDGE_DIR = Path(__file__).resolve().parent.parent / "mcp_bridge"
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_BUNDLED_PYTHON = _PACKAGE_ROOT / ".venv" / "Scripts" / "python.exe"
BRIDGE_PYTHON = os.environ.get(
    "BRIDGE_PYTHON",
    str(_BUNDLED_PYTHON if _BUNDLED_PYTHON.is_file() else sys.executable))
BRIDGE_PORT = int(os.environ.get("STM32COPILOT_MCP_PORT", "9600"))


def start_bridge():
    """启动适配服务并等待健康检查；返回子进程，调用方负责终止。"""
    env = dict(os.environ)
    env["STM32COPILOT_MCP_HOST"] = "0.0.0.0"
    env["STM32COPILOT_MCP_PORT"] = str(BRIDGE_PORT)
    proc = subprocess.Popen(
        [BRIDGE_PYTHON, str(BRIDGE_DIR / "http_bridge.py")],
        env=env, cwd=str(BRIDGE_DIR),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{BRIDGE_PORT}/health", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                print(f"[bridge] up, tools={data.get('tools')}")
                return proc
        except Exception:
            time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("适配服务 30 秒内未就绪")


def stop_bridge(proc):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar))

    def post_json(self, path: str, payload: dict, timeout=120):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{path}", data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST")
        with self.opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def stream(self, path: str, payload: dict, timeout=600):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{path}", data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST")
        with self.opener.open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("data:"):
                    body = line[5:].strip()
                    if body:
                        yield body


def login(client: Client):
    res = client.post_json("/api/user/signin", {"email": EMAIL, "password": PASSWORD})
    user = (res.get("data") or {}).get("user") or {}
    print(f"[login] {user.get('email')} role={user.get('role')}")


def parse_stream(chunks, out_path: Path) -> dict:
    subagents: list[dict] = []
    tools: list[dict] = []
    logs: list[str] = []
    answers: list[str] = []
    thinking_len = 0
    types: dict[str, int] = {}
    raw_lines: list[str] = []

    # 边收边落盘：即使中途被终止，也能保留已收到的证据
    with out_path.open("w", encoding="utf-8") as sink:
        for body in chunks:
            sink.write(body + "\n")
            sink.flush()
            raw_lines.append(body)
            try:
                d = json.loads(body)
            except json.JSONDecodeError:
                continue
            t = str(d.get("type") or "")
            types[t] = types.get(t, 0) + 1
            content = d.get("content")
            if t == "subagent_start":
                try:
                    info = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    info = {"raw": content}
                subagents.append({
                    "agent_id": (info or {}).get("agent_id"),
                    "agent_name": (info or {}).get("agent_name"),
                    "invocation_name": (info or {}).get("invocation_name"),
                    "task": ((info or {}).get("task") or "")[:300],
                })
            elif t == "tool":
                tools.append({
                    "tool_name": d.get("tool_name"),
                    "content": str(content)[:400] if content else "",
                })
            elif t == "execution_logs":
                logs.append(str(content)[:800])
            elif t in ("model_output", "final_answer"):
                if content:
                    answers.append(str(content))
            elif t in ("model_output_thinking", "model_output_deep_thinking"):
                thinking_len += len(str(content or ""))
    return {
        "subagents": subagents,
        "tools": tools,
        "execution_logs": logs,
        "answer": "".join(answers),
        "thinking_chars": thinking_len,
        "types": types,
        "raw_path": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--agent", type=int, default=8)
    ap.add_argument("--out", default="eval_result.json")
    ap.add_argument("--raw", default="eval_stream.sse")
    ap.add_argument("--bridge", action="store_true",
                    help="先拉起 mcp_bridge，跑完自动终止")
    args = ap.parse_args()

    bridge_proc = start_bridge() if args.bridge else None
    try:
        client = Client(BASE)
        login(client)
        payload = {
            "query": args.query,
            "agent_id": args.agent,
            # 平台 bug：history 为 None 时 save_conversation_user 会迭代 None
            "history": [],
        }
        out_path = Path(__file__).resolve().parent / args.raw
        result = parse_stream(client.stream("/api/agent/run", payload), out_path)
    finally:
        stop_bridge(bridge_proc)
    result["query"] = args.query
    result_path = Path(__file__).resolve().parent / args.out
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print(f"[types] {result['types']}")
    print(f"[subagents] {len(result['subagents'])}")
    for s in result["subagents"]:
        print(f"  - {s['agent_name']} ({s['invocation_name']}) id={s['agent_id']}")
    print(f"[tools] {len(result['tools'])}")
    for t in result["tools"]:
        print(f"  - {t['tool_name']}")
    print(f"[thinking] {result['thinking_chars']} chars")
    print(f"[answer] {len(result['answer'])} chars")
    if result["answer"]:
        print("--- answer ---")
        print(result["answer"][-1500:])
    print(f"[saved] {result_path}")


if __name__ == "__main__":
    main()
