# -*- coding: utf-8 -*-
"""Streamable HTTP 适配层冒烟测试（独立脚本，不计入 pytest 套件）。

验证链：HTTP 适配层启动 -> 官方 SDK 客户端（streamable_http_client）连接 ->
initialize / list_tools / call_tool / 未知工具容错 / 会话存活。

不碰 STM32Copilot 工作区文件，也不碰真实工程 linggou(z)：工具通过只读
sys.path 引用，测试工程在临时目录合成。

用法：
    <python> smoke_test_http.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BRIDGE = Path(__file__).with_name("http_bridge.py")
_SAME_DIR = Path(__file__).resolve().parent
_BUNDLED = Path(__file__).resolve().parent.parent / "tool_layer"
_DEFAULT = Path(os.environ.get("STM32COPILOT_HOME", "STM32Copilot"))


def _pick_root() -> Path:
    env = os.environ.get("STM32COPILOT_ROOT")
    if env:
        return Path(env).resolve()
    for candidate in (_SAME_DIR, _BUNDLED, _DEFAULT):
        if (candidate / "mcp_server" / "tools").is_dir():
            return candidate.resolve()
    return _DEFAULT


PROJECT_ROOT = _pick_root()
PORT = int(os.environ.get("STM32COPILOT_MCP_PORT", "9600"))
BASE_URL = f"http://127.0.0.1:{PORT}"

_UVPROJX_MINIMAL = '''<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<Project xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="project_projx.xsd">
  <SchemaVersion>2.1</SchemaVersion>
  <Targets>
    <Target>
      <TargetName>smoke(fz)</TargetName>
      <TargetOption>
        <TargetCommonOption>
          <Device>STM32F103C8</Device>
          <Vendor>STMicroelectronics</Vendor>
        </TargetCommonOption>
      </TargetOption>
      <Groups>
        <Group>
          <GroupName>Peripheral</GroupName>
          <Files>
            <File><FileName>main.c</FileName><FileType>1</FileType><FilePath>..\\Peripheral\\Src\\main.c</FilePath></File>
          </Files>
        </Group>
      </Groups>
    </Target>
  </Targets>
</Project>
'''


def make_synthetic_project(base: Path) -> Path:
    proj = base / "smoke(fz)"
    (proj / "MDK-ARM").mkdir(parents=True)
    (proj / "MDK-ARM" / "smoke(fz).uvprojx").write_text(_UVPROJX_MINIMAL, encoding="utf-8")
    return proj


def wait_health(timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.3)
    raise RuntimeError(f"适配层在 {timeout}s 内未就绪: {last_err}")


def main() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp_server.tools import TOOL_REGISTRY

    env = dict(os.environ)
    env["STM32COPILOT_ROOT"] = str(PROJECT_ROOT)
    env["STM32COPILOT_MCP_HOST"] = "127.0.0.1"
    env["STM32COPILOT_MCP_PORT"] = str(PORT)

    log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, str(BRIDGE)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=str(BRIDGE.parent),
    )
    tmp = Path(tempfile.mkdtemp(prefix="mcp_http_smoke_"))
    try:
        health = wait_health()
        assert health["ok"] is True
        assert health["tools"] == len(TOOL_REGISTRY), health
        print(f"[1] /health ok: {health['tools']} 个工具，transport={health['transport']}")

        proj = make_synthetic_project(tmp)

        async def run_client():
            async with streamable_http_client(f"{BASE_URL}/mcp") as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    print(f"[2] initialize ok: {init.server_info.name} v{init.server_info.version}")

                    tools_result = await session.list_tools()
                    got = sorted(t.name for t in tools_result.tools)
                    expected = sorted(TOOL_REGISTRY)
                    assert got == expected, f"工具清单不一致: {got} != {expected}"
                    print(f"[3] list_tools ok: {len(got)} 个工具与 TOOL_REGISTRY 一致")

                    for t in tools_result.tools:
                        entry = TOOL_REGISTRY[t.name]
                        assert t.input_schema == entry["schema"], f"{t.name}: schema 不一致"
                        assert t.annotations.read_only_hint is bool(entry["readonly"]), \
                            f"{t.name}: readOnlyHint 不一致"
                    n_ro = sum(1 for t in tools_result.tools if t.annotations.read_only_hint)
                    print(f"[4] schema 与 readOnlyHint 全一致（只读 {n_ro} / 写盘 {len(got) - n_ro}）")

                    result = await session.call_tool(
                        "init_project_profile", {"project_root": str(proj)})
                    assert not result.is_error, result.content
                    payload = json.loads(result.content[0].text)
                    assert payload.get("ok") is True, payload
                    print(f"[5] call_tool(init_project_profile) ok: "
                          f"targets={payload.get('targets')}")

                    try:
                        bad = await session.call_tool("no_such_tool", {})
                        print(f"[6] 未知工具未崩溃会话（is_error={bad.is_error}）")
                    except Exception as exc:  # noqa: BLE001
                        print(f"[6] 未知工具返回异常但不影响会话: {type(exc).__name__}")

                    again = await session.list_tools()
                    assert len(again.tools) == len(got), "未知工具调用后会话异常"
                    print("[7] 会话存活验证通过")

        import anyio
        anyio.run(run_client)
        print("HTTP 冒烟测试全部通过")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
        log.seek(0)
        tail = log.read()[-3000:]
        log.close()
        if proc.returncode not in (0, -15, 1):
            print("--- 适配层日志尾部 ---")
            print(tail)


if __name__ == "__main__":
    main()
