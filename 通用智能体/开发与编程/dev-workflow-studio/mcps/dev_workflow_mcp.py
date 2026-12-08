#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全流程项目开发工作室 —— MCP Server。

暴露 9 个确定性只读工具，供 1 个主控智能体与 4 个子智能体按职责分工调用：

==========================  ==============================================
工具                         主要使用方
==========================  ==============================================
list_stacks                  主控、需求与架构设计
locate_guideline             全部（检索工程方法论 DEV-xx-xx 编号）
check_spec_completeness      主控、需求与架构设计（门禁一）
estimate_effort              主控、需求与架构设计
check_code_quality           核心代码生成、代码安全与规范审查
scan_security                核心代码生成、代码安全与规范审查（门禁二）
check_contract_alignment     主控、代码安全与规范审查、测试与文档（门禁三上）
check_test_plan              主控、测试与文档（门禁三下）
render_delivery_card         主控、代码安全与规范审查（汇总交付卡）
==========================  ==============================================

运行方式
--------
    python dev_workflow_mcp.py --selftest                    # 不依赖 mcp 包的自检
    python dev_workflow_mcp.py                               # stdio（默认）
    python dev_workflow_mcp.py --transport http --port 8776  # Streamable HTTP
    python dev_workflow_mcp.py --transport sse --port 8776   # SSE

依赖：mcp>=1.2.0,<2（见 requirements.txt）。仅 --selftest 与纯逻辑调用不需要该依赖。
"""

from __future__ import annotations

import argparse
import functools
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dev_engine import (  # noqa: E402
    check_code_quality as _check_code_quality,
    check_contract_alignment as _check_contract_alignment,
    check_spec_completeness as _check_spec_completeness,
    check_test_plan as _check_test_plan,
    estimate_effort as _estimate_effort,
    list_stacks as _list_stacks,
    locate_guideline as _locate_guideline,
    render_delivery_card as _render_delivery_card,
    scan_security as _scan_security,
)

SERVER_NAME = "dev_workflow"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8776


def _guard(fn):
    """把参数异常和意外异常转为结构化错误字典，避免 MCP 会话中断。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            return {"error": str(exc), "error_type": "invalid_argument"}
        except Exception as exc:  # pragma: no cover - 兜底
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": "internal",
                "hint": "请检查参数类型与字段结构后重试",
            }

    return wrapper


# ---------------------------------------------------------------------------
# 1. 技术栈模板清单
# ---------------------------------------------------------------------------

@_guard
def list_stacks() -> dict:
    """列出支持的 5 套主流项目技术栈模板、推荐目录布局、测试框架与安全基线。"""
    return {
        "stacks": _list_stacks(),
        "note": "目录结构与基线为工程实践推荐模板，可按团队实际规范裁剪。",
    }


# ---------------------------------------------------------------------------
# 2. 工程方法论检索
# ---------------------------------------------------------------------------

@_guard
def locate_guideline(query: str, limit: int = 3) -> dict:
    """按关键词、章节号或条目编号检索工程规范方法论，返回 DEV-xx-xx 编号。"""
    return _locate_guideline(query, limit)


# ---------------------------------------------------------------------------
# 3. 门禁一：需求与架构规格完备性校验
# ---------------------------------------------------------------------------

@_guard
def check_spec_completeness(spec: dict) -> dict:
    """校验需求与架构规格七要素是否齐全，识别 TBD/待定占位符。

    返回 blocked 时严禁进入核心代码生成阶段。
    """
    if not isinstance(spec, dict):
        return {"error": "spec 必须是字典对象", "error_type": "invalid_argument"}
    return _check_spec_completeness(spec)


# ---------------------------------------------------------------------------
# 4. MVP 工作量经验估算
# ---------------------------------------------------------------------------

@_guard
def estimate_effort(
    module_count: int,
    endpoint_count: int = 0,
    complexity: str = "medium",
    has_auth: bool = False,
    has_database: bool = True,
) -> dict:
    """按模块数、接口数与复杂度估算 MVP 阶段人时与里程碑拆解。"""
    return _estimate_effort(
        module_count=module_count,
        endpoint_count=endpoint_count,
        complexity=complexity,
        has_auth=has_auth,
        has_database=has_database,
    )


# ---------------------------------------------------------------------------
# 5. 代码结构与可维护性检查
# ---------------------------------------------------------------------------

@_guard
def check_code_quality(code: str, filename: str = "app.py", language: str = "python") -> dict:
    """基于 Python AST（或其他语言行级规则）检查函数长度、参数量、圈复杂度、嵌套深度与标注覆盖率。"""
    return _check_code_quality(code, filename=filename, language=language)


# ---------------------------------------------------------------------------
# 6. 门禁二：代码安全与可靠性静态扫描
# ---------------------------------------------------------------------------

@_guard
def scan_security(code: str, filename: str = "app.py", language: str = "python", strict: bool = False) -> dict:
    """扫描硬编码密钥、SQL/命令注入、eval/exec、不安全反序列化、路径穿越等 10 类风险。

    内置测试目录、示例占位符与参数化 SQL 豁免规则以减少误报。本扫描为筛查提示，不替代人工审计。
    """
    return _scan_security(code, filename=filename, language=language, strict=strict)


# ---------------------------------------------------------------------------
# 7. 门禁三（上）：契约—代码—文档三方一致性核验
# ---------------------------------------------------------------------------

@_guard
def check_contract_alignment(
    contracts: list,
    code: str,
    docs: str = "",
    entities: list | None = None,
) -> dict:
    """核验架构契约、源码实现与项目文档三方一致性，检出未实现接口、文档漏写与文档幻觉接口。"""
    if not isinstance(contracts, list):
        return {"error": "contracts 必须是接口或函数契约列表", "error_type": "invalid_argument"}
    return _check_contract_alignment(contracts=contracts, code=code, docs=docs, entities=entities)


# ---------------------------------------------------------------------------
# 8. 门禁三（下）：测试质量与覆盖维度检查
# ---------------------------------------------------------------------------

@_guard
def check_test_plan(
    test_code: str,
    target_functions: list | None = None,
    language: str = "python",
) -> dict:
    """静态检查测试代码：用例数量、断言密度、空壳测试、异常/边界路径覆盖与脆弱 sleep/外网写法。"""
    return _check_test_plan(test_code=test_code, target_functions=target_functions, language=language)


# ---------------------------------------------------------------------------
# 9. 工程交付卡片渲染
# ---------------------------------------------------------------------------

@_guard
def render_delivery_card(
    project_name: str,
    spec: dict | None = None,
    quality: dict | None = None,
    security: dict | None = None,
    contract: dict | None = None,
    testing: dict | None = None,
) -> dict:
    """将五大检查结果汇总为标准 Markdown 交付卡；存在门禁阻断项时状态强制为 needs_fix。"""
    return _render_delivery_card(
        project_name=project_name,
        spec=spec,
        quality=quality,
        security=security,
        contract=contract,
        testing=testing,
    )


TOOL_FUNCS = [
    list_stacks,
    locate_guideline,
    check_spec_completeness,
    estimate_effort,
    check_code_quality,
    scan_security,
    check_contract_alignment,
    check_test_plan,
    render_delivery_card,
]


# ---------------------------------------------------------------------------
# FastMCP 服务构建
# ---------------------------------------------------------------------------

def build_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.transport_security import TransportSecuritySettings
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "当前安装的 mcp 版本不含 FastMCP。mcp 2.x 已将其更名为 MCPServer 且参数有变，"
            "本服务按 mcp 1.x API 编写。请执行：pip install 'mcp>=1.2.0,<2'，"
            "或按 requirements.txt 安装。原始错误：" + str(exc)
        ) from exc

    allowed_hosts = [
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"dev-workflow:{port}",
        f"{SERVER_NAME}:{port}",
    ]
    if host not in ("127.0.0.1", "localhost", "0.0.0.0"):
        allowed_hosts.append(f"{host}:{port}")

    mcp = FastMCP(
        SERVER_NAME,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=(host in ("127.0.0.1", "localhost")),
            allowed_hosts=allowed_hosts,
            allowed_origins=[],
        ),
    )

    for fn in TOOL_FUNCS:
        mcp.tool()(fn)

    return mcp


# ---------------------------------------------------------------------------
# 无依赖内置自检（--selftest）
# ---------------------------------------------------------------------------

def _selftest() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    # 1. 技术栈清单
    r = list_stacks()
    check("list_stacks 返回 5 套模板", len(r["stacks"]) == 5, f"{len(r['stacks'])} 套")

    # 2. 方法论检索
    r = locate_guideline("SQL注入 SEC-02", 2)
    check("locate_guideline 精准命中", r["matched"] >= 1 and r["results"][0]["code"] == "DEV-04-02", r["summary"])

    # 3. 门禁一：缺核心字段与占位符阻断
    r = check_spec_completeness({"project_name": "Demo", "tech_stack": "TBD"})
    check("check_spec_completeness 缺项阻断", r["verdict"] == "blocked", r["summary"])

    # 4. 门禁一：完整规格放行
    r_spec = check_spec_completeness(
        {
            "project_name": "CampusTaskHub",
            "target_users": "高校课程项目 5-20 人协作小组",
            "core_features": ["创建任务", "状态流转", "统计导出"],
            "tech_stack": "python-fastapi",
            "modules": ["api/tasks", "services/task_service", "repositories/task_repo"],
            "api_contracts": ["POST /api/tasks", "GET /api/tasks/{task_id}"],
            "non_functional": ["JWT 鉴权", "单接口 P95 < 200ms"],
        }
    )
    check("check_spec_completeness 完整放行", r_spec["verdict"] == "ready", r_spec["summary"])

    # 5. 工作量估算
    r = estimate_effort(module_count=3, endpoint_count=4, complexity="medium", has_auth=True, has_database=True)
    check("estimate_effort 计算有效", r["total_hours"] > 0 and len(r["breakdown"]) == 4, r["summary"])

    # 6. 门禁二：安全扫描捕获硬编码密钥与 SQL 拼接
    bad_code = (
        'API_KEY = "sk-live-99887766554433221100"\n'
        'def get_task(cursor, tid):\n'
        '    cursor.execute(f"SELECT * FROM tasks WHERE id = {tid}")\n'
    )
    r_bad_sec = scan_security(bad_code, filename="app/repo.py")
    check(
        "scan_security 捕获 blocker",
        r_bad_sec["verdict"] == "block" and r_bad_sec["counts"]["blocker"] >= 2,
        r_bad_sec["summary"],
    )

    # 7. 门禁二：安全代码（参数化 SQL + 环境变量）无误报
    good_code = (
        "import os\n"
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        'API_KEY = os.environ.get("APP_API_KEY", "")\n\n'
        '@app.post("/api/tasks")\n'
        "def create_task(title: str) -> dict:\n"
        '    """创建新任务并返回任务对象。"""\n'
        '    return {"title": title}\n\n'
        '@app.get("/api/tasks/{task_id}")\n'
        "def get_task(cursor, task_id: int) -> dict:\n"
        '    """按参数化查询读取任务详情。"""\n'
        '    cursor.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))\n'
        '    return {"id": task_id}\n'
    )
    r_good_sec = scan_security(good_code, filename="app/routes.py")
    check("scan_security 安全代码零误报", r_good_sec["verdict"] == "pass", r_good_sec["summary"])

    # 8. 代码质量体检
    r_qual = check_code_quality(good_code, filename="app/routes.py")
    check("check_code_quality 正常通过", r_qual["verdict"] == "pass" and r_qual["syntax_valid"], r_qual["summary"])

    # 9. 门禁三（上）：契约—代码—文档一致性
    good_doc = (
        "# CampusTaskHub\n"
        "## 安装与运行\n`pip install -r requirements.txt`\n`uvicorn app.main:app`\n`pytest`\n"
        "## 接口\n- POST /api/tasks\n- GET /api/tasks/{task_id}\n"
    )
    r_con = check_contract_alignment(["POST /api/tasks", "GET /api/tasks/{task_id}"], good_code, good_doc)
    check("check_contract_alignment 三方对齐", r_con["verdict"] == "pass", r_con["summary"])

    # 10. 门禁三（下）：测试质量检查（拦截空壳测试 + 放行完整测试）
    empty_test = "def test_create_task():\n    x = 1 + 1\n"
    r_empty_t = check_test_plan(empty_test)
    check("check_test_plan 拦截空壳测试", r_empty_t["verdict"] == "blocked", r_empty_t["summary"])

    good_test = (
        "import pytest\n"
        "def test_create_task_happy():\n"
        "    assert create_task('demo')['title'] == 'demo'\n"
        "def test_create_task_invalid_error():\n"
        "    with pytest.raises(ValueError):\n"
        "        create_task('')\n"
        "def test_get_task_empty_boundary():\n"
        "    assert get_task(None, 0)['id'] == 0\n"
    )
    r_good_t = check_test_plan(good_test, target_functions=["create_task", "get_task"])
    check("check_test_plan 完整测试放行", r_good_t["verdict"] == "pass", r_good_t["summary"])

    # 11. 交付卡片渲染（含阻断不可放行校验）
    r_card_block = render_delivery_card(
        "CampusTaskHub",
        spec=r_spec,
        quality=r_qual,
        security=r_bad_sec,
        contract=r_con,
        testing=r_good_t,
    )
    check("render_delivery_card 遇安全阻断强制 needs_fix", r_card_block["status"] == "needs_fix", r_card_block["status"])

    r_card_ok = render_delivery_card(
        "CampusTaskHub",
        spec=r_spec,
        quality=r_qual,
        security=r_good_sec,
        contract=r_con,
        testing=r_good_t,
    )
    check("render_delivery_card 全绿可交付", r_card_ok["status"] == "ready_for_handoff", r_card_ok["status"])

    # 12. 异常参数结构化容错
    r_err = estimate_effort(module_count=0)
    check("非法参数返回结构化错误", r_err.get("error_type") == "invalid_argument", str(r_err.get("error")))

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    print(f"\nselftest: {passed}/{total} 通过")
    if passed < total:
        print("存在未通过项，请修复后再提交。")
        return 1
    print(f"工具数：{len(TOOL_FUNCS)}，断言数：{total}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="全流程项目开发工作室 MCP Server")
    parser.add_argument("--selftest", action="store_true", help="运行自检（不依赖 mcp 包）")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse", "http"], help="传输方式")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"监听地址，默认 {DEFAULT_HOST}")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP/SSE 端口，默认 {DEFAULT_PORT}")
    args = parser.parse_args()

    if args.selftest:
        return _selftest()

    mcp = build_server(host=args.host, port=args.port)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    elif args.transport == "sse":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.run(transport="sse")
    else:
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except SystemExit:
        raise
    except Exception:  # pragma: no cover
        traceback.print_exc()
        sys.exit(1)
