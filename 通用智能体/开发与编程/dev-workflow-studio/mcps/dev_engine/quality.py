"""代码结构与可维护性确定性质量体检（基于 Python AST）。"""

from __future__ import annotations

import ast
import re

MAX_FUNC_LINES = 50
MAX_FUNC_PARAMS = 6
MAX_BRANCH_COMPLEXITY = 10
MAX_NESTING_DEPTH = 4


def _branch_complexity(node: ast.AST) -> int:
    """近似圈复杂度：1 + 分支节点数。"""
    score = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += max(0, len(child.values) - 1)
    return score


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    """计算函数体最大控制流嵌套深度。"""
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
            best = max(best, _max_nesting(child, depth + 1))
        else:
            best = max(best, _max_nesting(child, depth))
    return best


def check_code_quality(code: str, filename: str = "app.py", language: str = "python") -> dict:
    """分析代码结构质量：函数长度、参数数量、圈复杂度、嵌套深度、类型标注与文档字符串覆盖率。"""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code 不能为空")

    lines = code.splitlines()
    total_lines = len(lines)
    non_empty_lines = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
    lang = (language or "python").strip().lower()

    issues: list[dict] = []
    functions_report: list[dict] = []

    if lang in ("python", "py") or filename.endswith(".py"):
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return {
                "file": filename,
                "verdict": "block",
                "syntax_valid": False,
                "metrics": {"total_lines": total_lines, "non_empty_lines": non_empty_lines},
                "issues": [
                    {
                        "code": "QUAL-00",
                        "severity": "blocker",
                        "line": exc.lineno or 1,
                        "message": f"Python 语法解析失败：{exc.msg}",
                        "guideline": "DEV-03-01",
                    }
                ],
                "functions": [],
                "summary": f"代码存在语法错误（第 {exc.lineno or 1} 行：{exc.msg}），无法通过质量检查。",
            }

        public_funcs = 0
        typed_funcs = 0
        doc_funcs = 0

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
                length = end_line - node.lineno + 1
                params = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
                params += [a.arg for a in node.args.kwonlyargs]
                param_count = len(params)
                complexity = _branch_complexity(node)
                nesting = _max_nesting(node, 0)
                has_doc = ast.get_docstring(node) is not None
                has_types = (node.returns is not None) or any(
                    a.annotation is not None for a in node.args.args if a.arg not in ("self", "cls")
                )

                if not node.name.startswith("_"):
                    public_funcs += 1
                    if has_types:
                        typed_funcs += 1
                    if has_doc:
                        doc_funcs += 1

                functions_report.append(
                    {
                        "name": node.name,
                        "line": node.lineno,
                        "lines": length,
                        "params": param_count,
                        "complexity": complexity,
                        "max_nesting": nesting,
                        "has_docstring": has_doc,
                        "has_type_hints": has_types,
                    }
                )

                if length > MAX_FUNC_LINES:
                    issues.append(
                        {
                            "code": "QUAL-01",
                            "severity": "major",
                            "line": node.lineno,
                            "message": f"函数 `{node.name}` 长度为 {length} 行（建议 ≤ {MAX_FUNC_LINES} 行），应拆分辅助子函数",
                            "guideline": "DEV-03-01",
                        }
                    )
                if param_count > MAX_FUNC_PARAMS:
                    issues.append(
                        {
                            "code": "QUAL-02",
                            "severity": "major",
                            "line": node.lineno,
                            "message": f"函数 `{node.name}` 参数数量为 {param_count} 个（建议 ≤ {MAX_FUNC_PARAMS} 个），建议封装为配置/数据对象",
                            "guideline": "DEV-03-01",
                        }
                    )
                if complexity > MAX_BRANCH_COMPLEXITY:
                    issues.append(
                        {
                            "code": "QUAL-03",
                            "severity": "major",
                            "line": node.lineno,
                            "message": f"函数 `{node.name}` 圈复杂度为 {complexity}（建议 ≤ {MAX_BRANCH_COMPLEXITY}），分支过多难测试",
                            "guideline": "DEV-03-01",
                        }
                    )
                if nesting > MAX_NESTING_DEPTH:
                    issues.append(
                        {
                            "code": "QUAL-04",
                            "severity": "minor",
                            "line": node.lineno,
                            "message": f"函数 `{node.name}` 控制流最大嵌套 {nesting} 层（建议 ≤ {MAX_NESTING_DEPTH} 层），可用早返回（Guard Clause）扁平化",
                            "guideline": "DEV-03-01",
                        }
                    )

        type_ratio = round(typed_funcs / public_funcs, 2) if public_funcs else 1.0
        doc_ratio = round(doc_funcs / public_funcs, 2) if public_funcs else 1.0

        if public_funcs >= 2 and type_ratio < 0.5:
            issues.append(
                {
                    "code": "QUAL-05",
                    "severity": "minor",
                    "line": 1,
                    "message": f"公开函数类型标注覆盖率偏低（{int(type_ratio * 100)}%），建议补齐入参与返回类型",
                    "guideline": "DEV-03-02",
                }
            )
        if public_funcs >= 2 and doc_ratio < 0.5:
            issues.append(
                {
                    "code": "QUAL-06",
                    "severity": "minor",
                    "line": 1,
                    "message": f"公开函数文档字符串覆盖率偏低（{int(doc_ratio * 100)}%），建议补充简明职责说明",
                    "guideline": "DEV-03-02",
                }
            )

        # 未用 with 直接 open(...) 检查
        for idx, ln in enumerate(lines, start=1):
            stripped = ln.strip()
            if stripped.startswith("#"):
                continue
            if re.search(r"=\s*open\s*\(", stripped) and not stripped.startswith("with "):
                issues.append(
                    {
                        "code": "QUAL-07",
                        "severity": "minor",
                        "line": idx,
                        "message": "直接赋值调用 open()，建议改用 with 上下文管理器防止文件句柄泄漏",
                        "guideline": "DEV-03-03",
                    }
                )

        major_count = sum(1 for i in issues if i["severity"] == "major")
        minor_count = sum(1 for i in issues if i["severity"] == "minor")
        verdict = "needs_revision" if major_count > 0 else ("pass_with_notes" if minor_count > 0 else "pass")

        return {
            "file": filename,
            "verdict": verdict,
            "syntax_valid": True,
            "metrics": {
                "total_lines": total_lines,
                "non_empty_lines": non_empty_lines,
                "function_count": len(functions_report),
                "public_function_count": public_funcs,
                "type_hint_coverage": type_ratio,
                "docstring_coverage": doc_ratio,
            },
            "issues": issues,
            "functions": functions_report,
            "summary": f"代码质量检查：{verdict}（{len(functions_report)} 个函数，major={major_count} / minor={minor_count}）。",
        }

    # 非 Python 语言的基础行级结构检查
    long_lines = [idx for idx, ln in enumerate(lines, start=1) if len(ln) > 140]
    if len(long_lines) >= 3:
        issues.append(
            {
                "code": "QUAL-08",
                "severity": "minor",
                "line": long_lines[0],
                "message": f"存在 {len(long_lines)} 行超过 140 字符的超长代码行，影响可读性",
                "guideline": "DEV-03-01",
            }
        )
    if total_lines > 400:
        issues.append(
            {
                "code": "QUAL-01",
                "severity": "major",
                "line": 1,
                "message": f"单文件长度 {total_lines} 行偏大，建议按分层架构拆分为多个模块",
                "guideline": "DEV-02-01",
            }
        )

    major_count = sum(1 for i in issues if i["severity"] == "major")
    minor_count = sum(1 for i in issues if i["severity"] == "minor")
    verdict = "needs_revision" if major_count > 0 else ("pass_with_notes" if minor_count > 0 else "pass")
    return {
        "file": filename,
        "verdict": verdict,
        "syntax_valid": True,
        "metrics": {"total_lines": total_lines, "non_empty_lines": non_empty_lines},
        "issues": issues,
        "functions": [],
        "summary": f"通用代码结构检查（{lang}）：{verdict}（major={major_count} / minor={minor_count}）。",
    }
