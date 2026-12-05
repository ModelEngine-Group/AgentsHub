#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""代码审查 MCP 服务（Code Review Lint MCP Server）。

提供两个工具：
  - lint_code(code, language)     风格 + 正确性 + 性能检查
  - security_scan(code, language) 安全问题专项

设计要点：
  1. 零依赖可跑：内置基于 AST 的规则，不装 ruff/bandit 也有输出
  2. 有则增强：装了 ruff / bandit 会自动合并它们的结果
  3. 绝不执行用户代码：只做 AST 解析和正则匹配
  4. 返回永远结构化 JSON，逼着模型引用真实行号
  5. 外部工具失败时**显式报错**，绝不静默返回"无问题"

用法：
  python lint_mcp.py                          # stdio 模式
  python lint_mcp.py --sse 8765               # SSE，默认只监听 127.0.0.1
  python lint_mcp.py --sse 8765 --host 0.0.0.0  # SSE，允许容器经宿主机网关接入
  python lint_mcp.py --selftest               # 自测，不依赖 mcp 包
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

MAX_BYTES = 50 * 1024
MAX_ISSUES = 200

SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}

# --------------------------------------------------------------------------
# 内置规则：基于 AST 的确定性检查（无需任何第三方库）
# --------------------------------------------------------------------------

SECURITY_CALLS = {
    "eval": ("high", "CWE-95", "使用 eval 执行动态代码，存在代码注入风险"),
    "exec": ("high", "CWE-95", "使用 exec 执行动态代码，存在代码注入风险"),
    "os.system": ("high", "CWE-78", "使用 os.system 执行 shell 命令，存在命令注入风险"),
    "os.popen": ("high", "CWE-78", "使用 os.popen 执行 shell 命令，存在命令注入风险"),
    "pickle.loads": ("high", "CWE-502", "反序列化不可信数据，存在远程代码执行风险"),
    "yaml.load": ("medium", "CWE-502", "yaml.load 未使用 SafeLoader，可能执行任意对象"),
}

SQL_RE = re.compile(r"^\s*(SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM)\b", re.I)
SQL_ANYWHERE_RE = re.compile(r"\b(SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM)\b", re.I)

# 只有流向这些数据库调用时才判定注入，避免把日志/提示文案误报成 SQL 注入
DB_CALL_NAMES = {
    "execute", "executemany", "executescript",
    "query", "raw", "fetchall", "fetchone",
}

SECRET_RE = re.compile(
    r"""(?i)\b(password|passwd|pwd|secret|token|api_key|apikey)\b\s*=\s*["'][^"']{4,}["']"""
)


def _issue(line: int, col: int, code: str, severity: str, message: str,
           category: str, source: str = "builtin") -> dict:
    return {
        "line": line,
        "col": col,
        "code": code,
        "severity": severity,
        "category": category,
        "message": message,
        "source": source,
    }


def _dotted(node: ast.AST) -> str:
    """把 ast.Attribute 链还原成 a.b.c 字符串。"""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _flatten_str_parts(node: ast.AST) -> list[ast.AST]:
    """把 a + b + c 或 f-string 拆成叶子节点列表。"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_str_parts(node.left) + _flatten_str_parts(node.right)
    if isinstance(node, ast.JoinedStr):
        return list(node.values)
    return [node]


def _constant_str_value(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_sql_constructor(node: ast.AST) -> bool:
    """判断一个表达式是否在构造 SQL 语句。

    条件：
      1. 存在以 SQL 关键字开头的字符串字面量片段
      2. 至少有一个非纯常量的片段参与拼接（说明是动态构造）
    """
    parts = _flatten_str_parts(node)
    if len(parts) < 2:
        return False

    has_sql_literal = False
    has_dynamic = False
    for part in parts:
        if isinstance(part, ast.FormattedValue):
            has_dynamic = True
            continue
        value = _constant_str_value(part)
        if value is None:
            has_dynamic = True
            continue
        if SQL_RE.match(value):
            has_sql_literal = True
    return has_sql_literal and has_dynamic


def _builtin_checks(code: str) -> list[dict]:
    issues: list[dict] = []
    lines = code.splitlines()

    # 1) 行超长（简单风格项）
    for idx, raw in enumerate(lines, 1):
        if len(raw) > 120:
            issues.append(_issue(idx, 121, "E501", "low",
                                 f"行长度 {len(raw)} 超过 120 字符", "style"))

    # 2) 硬编码敏感信息
    for idx, raw in enumerate(lines, 1):
        if SECRET_RE.search(raw):
            issues.append(_issue(idx, 1, "SEC001", "high",
                                 "疑似硬编码凭据，应使用环境变量或密钥管理", "security"))

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        # E999 是阻断性诊断：调用方必须看到它，不能被模式过滤掉
        issues.append(_issue(exc.lineno or 1, exc.offset or 1, "E999", "high",
                             f"语法错误：{exc.msg}（无法解析，后续检查不完整）",
                             "correctness"))
        return issues

    open_in_with: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and \
                        getattr(item.context_expr.func, "id", "") == "open":
                    open_in_with.add(id(item.context_expr))

    for node in ast.walk(tree):
        # 3) 可变默认参数
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + \
                    [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append(_issue(default.lineno, default.col_offset + 1,
                                         "B006", "medium",
                                         f"函数 {node.name} 使用可变对象作默认参数，"
                                         "多次调用会共享同一对象", "correctness"))

        # 4) 裸 except
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(_issue(node.lineno, node.col_offset + 1, "E722", "medium",
                                 "裸 except 会吞掉包括 KeyboardInterrupt 在内的所有异常",
                                 "correctness"))

        # 5) 危险调用
        if isinstance(node, ast.Call):
            name = _dotted(node.func) if isinstance(node.func, ast.Attribute) \
                else getattr(node.func, "id", "")
            if name in SECURITY_CALLS:
                sev, cwe, msg = SECURITY_CALLS[name]
                issues.append(_issue(node.lineno, node.col_offset + 1, cwe, sev, msg,
                                     "security"))

            short_name = name.split(".")[-1].lower()

            # 6) subprocess shell=True
            if short_name in ("run", "call", "popen") and name.startswith("subprocess"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) \
                            and kw.value.value is True:
                        issues.append(_issue(node.lineno, node.col_offset + 1,
                                             "CWE-78", "high",
                                             "subprocess 使用 shell=True，参数可控时可命令注入",
                                             "security"))

            # 7) open 未用 with
            if getattr(node.func, "id", "") == "open" and id(node) not in open_in_with:
                issues.append(_issue(node.lineno, node.col_offset + 1, "SIM115", "low",
                                     "文件未使用 with 管理，异常路径下可能泄漏句柄",
                                     "correctness"))

            # 8) SQL 注入：只认「流向数据库调用」的动态拼接
            if short_name in DB_CALL_NAMES:
                candidates = list(node.args) + [kw.value for kw in node.keywords]
                for arg in candidates:
                    if _is_sql_constructor(arg):
                        issues.append(_issue(
                            node.lineno, node.col_offset + 1, "CWE-89", "high",
                            "SQL 语句由动态拼接构造并直接执行，存在注入风险，应使用参数化查询",
                            "security"))
                        break

    return issues


# --------------------------------------------------------------------------
# 可选增强：ruff / bandit
# --------------------------------------------------------------------------

def _tool_failure(tool: str, reason: str) -> dict:
    return _issue(1, 1, f"TOOL_{tool.upper()}", "medium",
                  f"{tool} 执行失败：{reason}。本次结果不含该工具的检查项，请勿视为“未发现问题”",
                  "tooling")


def _run_ruff(code: str) -> list[dict]:
    exe = shutil.which("ruff")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "check", "--output-format", "json", "--stdin-filename", "snippet.py", "-"],
            input=code, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
        )
    except subprocess.TimeoutExpired:
        return [_tool_failure("ruff", "执行超时（20s）")]
    except Exception as exc:
        return [_tool_failure("ruff", f"{type(exc).__name__}: {exc}")]

    # ruff 退出码 1 表示"发现问题"，属正常；>1 才是自身故障
    if proc.returncode > 1:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        return [_tool_failure("ruff", f"退出码 {proc.returncode}，{detail}")]
    try:
        data = json.loads(proc.stdout or "[]")
    except Exception:
        return [_tool_failure("ruff", "输出不是合法 JSON")]

    out = []
    for item in data:
        loc = item.get("location") or {}
        out.append(_issue(
            loc.get("row", 1), loc.get("column", 1),
            item.get("code") or "RUFF", "medium",
            (item.get("message") or "").strip(), "style", source="ruff",
        ))
    return out


def _run_bandit(code: str) -> list[dict]:
    exe = shutil.which("bandit")
    if not exe:
        return []
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as fh:
            fh.write(code)
            tmp = fh.name
        proc = subprocess.run(
            [exe, "-f", "json", "-q", tmp],
            capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
    except subprocess.TimeoutExpired:
        return [_tool_failure("bandit", "执行超时（60s）")]
    except Exception as exc:
        return [_tool_failure("bandit", f"{type(exc).__name__}: {exc}")]
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    # bandit 退出码 1 表示"发现问题"；>1 表示自身故障
    if proc.returncode > 1:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        return [_tool_failure("bandit", f"退出码 {proc.returncode}，{detail}")]
    try:
        data = json.loads(proc.stdout or "{}")
    except Exception:
        return [_tool_failure("bandit", "输出不是合法 JSON")]

    out = []
    for item in data.get("results", []):
        sev = (item.get("issue_severity") or "LOW").lower()
        out.append(_issue(
            item.get("line_number", 1), item.get("col_offset", 0) + 1,
            item.get("test_id") or "BANDIT", sev,
            (item.get("issue_text") or "").strip(), "security", source="bandit",
        ))
    return out


# --------------------------------------------------------------------------
# 对外逻辑
# --------------------------------------------------------------------------

def _guard(code) -> dict | None:
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "error": "code 为空，请提供需要审查的代码"}
    if len(code.encode("utf-8")) > MAX_BYTES:
        return {"ok": False, "error": f"代码超过 {MAX_BYTES // 1024}KB 上限，请分段提交"}
    return None


def _dedupe(issues: list[dict]) -> list[dict]:
    """同一行同一规则码只保留一条（内置规则在前，优先保留中文说明）。"""
    merged: dict[tuple, dict] = {}
    for it in issues:
        key = (it["line"], it["code"])
        if key in merged:
            prev = merged[key]
            srcs = {prev.get("source", "builtin"), it.get("source", "builtin")}
            prev["source"] = "+".join(sorted(srcs))
            continue
        merged[key] = it
    out = list(merged.values())
    out.sort(key=lambda x: (SEVERITY_RANK.get(x["severity"], 9), x["line"]))
    return out[:MAX_ISSUES]


def analyze(code: str, language: str = "python", only_security: bool = False) -> dict:
    guard = _guard(code)
    if guard:
        return guard
    if (language or "").lower() not in ("python", "py"):
        return {"ok": False, "error": f"暂只支持 python，收到：{language}"}

    builtin = _builtin_checks(code)
    ruff_issues = _run_ruff(code)

    if only_security:
        # 安全模式：bandit + 内置安全项 + 阻断性诊断(E999) + 工具故障
        issues = _run_bandit(code) + [
            i for i in builtin
            if i["category"] == "security" or i["code"] == "E999"
        ]
        # ruff 自身故障也要报出来，但不采用它的风格类结果
        issues += [i for i in ruff_issues if i["category"] == "tooling"]
    else:
        issues = builtin + ruff_issues

    issues = _dedupe(issues)

    summary = {"high": 0, "medium": 0, "low": 0}
    for it in issues:
        summary[it["severity"]] = summary.get(it["severity"], 0) + 1

    tool_errors = [i for i in issues if i["category"] == "tooling"]
    return {
        "ok": True,
        "language": "python",
        "total": len(issues),
        "summary": summary,
        "issues": issues,
        "tool_errors": len(tool_errors),
        "note": ("内置 AST 规则 + 可选的 ruff/bandit。未执行任何用户代码。"
                 "若 tool_errors > 0，说明对应工具未成功运行，不能据此判断“无问题”。"),
    }


def build_mcp():
    """延迟导入 mcp，保证 --selftest 不需要安装 SDK。"""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # mcp 2.x 把 FastMCP 改名成 MCPServer
        raise SystemExit(
            "需要 MCP Python SDK 1.x，请执行：\n"
            "    pip install \"mcp>=1.9.2,<2\"\n"
            "(mcp 2.x 已把 FastMCP 改名为 MCPServer，本文件按 1.x API 编写)\n"
            f"原始错误：{exc}"
        ) from exc

    mcp = FastMCP("code-review-lint")

    @mcp.tool()
    def lint_code(code: str, language: str = "python") -> dict:
        """审查 Python 代码，返回结构化问题清单（行号、严重度、依据）。

        Args:
            code: 待审查的代码全文。
            language: 目前仅支持 python。
        """
        return analyze(code, language, only_security=False)

    @mcp.tool()
    def security_scan(code: str, language: str = "python") -> dict:
        """只做安全检查（注入、命令执行、反序列化、硬编码凭据等）。

        Args:
            code: 待扫描的代码全文。
            language: 目前仅支持 python。
        """
        return analyze(code, language, only_security=True)

    return mcp


# --------------------------------------------------------------------------
# 自测
# --------------------------------------------------------------------------

SELFTEST_CASES = {
    "可变默认参数": "def f(a=[]):\n    a.append(1)\n    return a\n",
    "裸except": "def f():\n    try:\n        pass\n    except:\n        pass\n",
    "SQL拼接": "def q(cur, name):\n    cur.execute(\"SELECT * FROM t WHERE n='\" + name + \"'\")\n",
    "命令注入": "import os\ndef f(cmd):\n    os.system(cmd)\n",
    "资源泄漏": "def f(p):\n    fh = open(p)\n    return fh.read()\n",
    "正确代码": "def add(a: int, b: int) -> int:\n    \"\"\"求和。\"\"\"\n    return a + b\n",
    # 误报对照：SQL 关键字出现在日志文案里，但没有流向数据库调用
    "误报对照-日志拼接": (
        "def log(msg):\n"
        "    print(\"UPDATE failed: \" + msg)\n"
    ),
    # 误报对照：纯常量拼接，不涉及动态输入
    "误报对照-常量拼接": (
        "SQL = \"SELECT * FROM t WHERE 1=1\" + \" AND id=1\"\n"
    ),
    # 假阴性对照：语法错误必须出现在结果里
    "语法错误": "def broken(:\n    pass\n",
}


def run_selftest() -> int:
    print("=== selftest ===")
    bad = 0
    print("--- lint_code 模式（ruff + 内置）---")
    for name, src in SELFTEST_CASES.items():
        res = analyze(src)
        codes = [i["code"] for i in res.get("issues", [])]
        print(f"{name:16s} total={res.get('total'):<3} codes={codes}")

        if name == "正确代码" and res.get("total"):
            bad += 1
            print("   !! 正确代码被误报")
        if name.startswith("误报对照") and res.get("total"):
            bad += 1
            print("   !! 误报对照被误报")
        if name in ("可变默认参数", "裸except", "SQL拼接", "命令注入", "资源泄漏", "语法错误") \
                and not res.get("total"):
            bad += 1
            print("   !! 应命中但未命中")

    print("--- security_scan 模式（bandit + 内置安全规则）---")
    for name in ("SQL拼接", "命令注入", "正确代码", "语法错误", "误报对照-日志拼接"):
        res = analyze(SELFTEST_CASES[name], only_security=True)
        codes = [i["code"] for i in res.get("issues", [])]
        print(f"{name:16s} total={res.get('total'):<3} codes={codes}")

        if name in ("正确代码", "误报对照-日志拼接") and res.get("total"):
            bad += 1
            print("   !! 安全模式误报")
        if name in ("SQL拼接", "命令注入", "语法错误") and not res.get("total"):
            bad += 1
            print("   !! 安全模式漏检（含语法错误未被保留）")

    print("--- 语法错误在两种模式下都必须保留 E999 ---")
    for mode in (False, True):
        res = analyze(SELFTEST_CASES["语法错误"], only_security=mode)
        codes = [i["code"] for i in res.get("issues", [])]
        ok = "E999" in codes
        print(f"  security={mode} -> {codes} {'OK' if ok else 'FAIL'}")
        if not ok:
            bad += 1

    print("=== done, problems:", bad, "===")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(run_selftest())

    port = None
    if "--sse" in sys.argv:
        idx = sys.argv.index("--sse")
        port = int(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 else 8765

    host = "127.0.0.1"
    if "--host" in sys.argv:
        idx = sys.argv.index("--host")
        if len(sys.argv) > idx + 1:
            host = sys.argv[idx + 1]
    host = os.environ.get("LINT_MCP_HOST", host)

    server = build_mcp()
    if port:
        from mcp.server.transport_security import TransportSecuritySettings

        # Nexent 跑在容器里，访问宿主机用的是 host.docker.internal，
        # 必须加进白名单，否则 SDK 的 DNS 重绑定保护会返回 421。
        extra = [h.strip() for h in
                 os.environ.get("LINT_MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
        server.settings.host = host
        server.settings.port = port
        server.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                "127.0.0.1:*", "localhost:*", "[::1]:*", "host.docker.internal:*",
            ] + extra,
        )
        if host == "0.0.0.0":
            print("WARNING: 监听 0.0.0.0 表示同网段其他主机也能访问本服务（无鉴权）。"
                  "仅在可信网络中使用，或改用 --host 127.0.0.1 配合端口转发。",
                  file=sys.stderr)
        server.run(transport="sse")
    else:
        server.run()
