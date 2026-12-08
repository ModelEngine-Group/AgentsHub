"""测试计划与测试代码质量确定性校验（Gate 3 下半部分）。"""

from __future__ import annotations

import ast
import re

_ERROR_HINTS = (
    "error",
    "invalid",
    "fail",
    "missing",
    "raises",
    "exception",
    "bad",
    "reject",
    "400",
    "401",
    "403",
    "404",
    "422",
    "异常",
    "非法",
    "缺失",
    "失败",
    "拦截",
    "阻断",
)
_BOUNDARY_HINTS = (
    "empty",
    "zero",
    "null",
    "none",
    "max",
    "min",
    "limit",
    "boundary",
    "edge",
    "overflow",
    "blank",
    "long",
    "边界",
    "空值",
    "超长",
    "极值",
    "上限",
    "下限",
)


def _count_asserts_in_func(node: ast.AST) -> int:
    count = 0
    for child in ast.walk(node):
        if isinstance(child, ast.Assert):
            count += 1
        elif isinstance(child, ast.Call):
            if isinstance(child.func, ast.Attribute):
                attr = child.func.attr
                if attr.startswith("assert") or attr in ("raises", "warns"):
                    count += 1
            elif isinstance(child.func, ast.Name) and child.func.id in ("raises",):
                count += 1
    return count


def check_test_plan(
    test_code: str,
    target_functions: list[str] | None = None,
    language: str = "python",
) -> dict:
    """门禁三（下）：检查测试套件是否覆盖正常/异常/边界三类路径，是否存在空壳测试或脆弱写法。"""
    if not isinstance(test_code, str) or not test_code.strip():
        raise ValueError("test_code 不能为空，请传入单元测试代码")

    lang = (language or "python").strip().lower()
    issues: list[dict] = []
    test_names: list[str] = []
    empty_tests: list[str] = []
    total_asserts = 0
    uses_sleep = bool(re.search(r"\btime\.sleep\s*\(|\bsetTimeout\s*\(", test_code))
    uses_real_http = bool(re.search(r"https?://(?!(?:127\.0\.0\.1|localhost|example\.com))", test_code))

    if lang in ("python", "py"):
        try:
            tree = ast.parse(test_code)
        except SyntaxError as exc:
            return {
                "verdict": "blocked",
                "gate_passed": False,
                "test_count": 0,
                "assertion_count": 0,
                "issues": [
                    {
                        "code": "TEST-00",
                        "severity": "blocker",
                        "message": f"测试代码存在语法错误（第 {exc.lineno or 1} 行：{exc.msg}）",
                        "guideline": "DEV-05-02",
                    }
                ],
                "summary": f"测试门禁阻断（blocked）：测试代码语法解析失败（第 {exc.lineno or 1} 行）。",
            }

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                test_names.append(node.name)
                n_assert = _count_asserts_in_func(node)
                total_asserts += n_assert
                if n_assert == 0:
                    empty_tests.append(node.name)
    else:
        # JS/TS/Go 通用正则统计
        test_names = re.findall(r"""\b(?:it|test)\s*\(\s*["'`]([^"'`]+)["'`]|\bfunc\s+(Test\w+)\s*\(""", test_code)
        test_names = [a or b for a, b in test_names]
        total_asserts = len(re.findall(r"\b(?:expect\s*\(|assert\w*\s*\(|t\.(?:Error|Fatal|Errorf|Fatalf)\s*\()", test_code))

    low_code = test_code.lower()
    joined_names = " ".join(test_names).lower()

    has_happy = len(test_names) > 0
    has_error = any(h in joined_names or h in low_code for h in _ERROR_HINTS)
    has_boundary = any(h in joined_names or h in low_code for h in _BOUNDARY_HINTS)

    if len(test_names) == 0:
        issues.append(
            {
                "code": "TEST-01",
                "severity": "blocker",
                "message": "未检测到任何有效测试函数（如 Python test_* / JS test() / Go Test*）",
                "guideline": "DEV-05-01",
            }
        )
    elif len(test_names) < 3:
        issues.append(
            {
                "code": "TEST-02",
                "severity": "major",
                "message": f"仅检测到 {len(test_names)} 个测试用例，建议至少包含 3 个用例覆盖正常/异常/边界三类场景",
                "guideline": "DEV-05-01",
            }
        )

    if empty_tests:
        issues.append(
            {
                "code": "TEST-03",
                "severity": "blocker",
                "message": f"存在无断言的空壳测试：{', '.join(empty_tests)}（DEV-05-02）",
                "guideline": "DEV-05-02",
            }
        )
    elif len(test_names) > 0 and total_asserts == 0:
        issues.append(
            {
                "code": "TEST-03",
                "severity": "blocker",
                "message": "测试代码中未检测到任何断言语句（assert / assertEqual / expect）",
                "guideline": "DEV-05-02",
            }
        )

    if len(test_names) > 0 and not has_error:
        issues.append(
            {
                "code": "TEST-04",
                "severity": "major",
                "message": "未覆盖异常/非法输入路径（Error Path），建议补充异常抛出或错误码断言",
                "guideline": "DEV-05-01",
            }
        )
    if len(test_names) > 0 and not has_boundary:
        issues.append(
            {
                "code": "TEST-05",
                "severity": "minor",
                "message": "未明显覆盖边界条件（如空值、0、超长输入、上限阈值）",
                "guideline": "DEV-05-01",
            }
        )
    if uses_sleep:
        issues.append(
            {
                "code": "TEST-06",
                "severity": "minor",
                "message": "测试中使用了 sleep/setTimeout，可能导致偶发超时或不稳定（DEV-05-03）",
                "guideline": "DEV-05-03",
            }
        )
    if uses_real_http:
        issues.append(
            {
                "code": "TEST-07",
                "severity": "minor",
                "message": "测试中出现外部真实 URL，建议改为本地 Mock/夹具保证离线可重复执行",
                "guideline": "DEV-05-03",
            }
        )

    uncovered_targets: list[str] = []
    for fn in target_functions or []:
        if isinstance(fn, str) and fn.strip() and fn.strip() not in test_code:
            uncovered_targets.append(fn.strip())
    if uncovered_targets:
        issues.append(
            {
                "code": "TEST-08",
                "severity": "major",
                "message": f"以下核心目标函数未在测试代码中被引用：{', '.join(uncovered_targets)}",
                "guideline": "DEV-05-01",
            }
        )

    has_blocker = any(i["severity"] == "blocker" for i in issues)
    has_major = any(i["severity"] == "major" for i in issues)

    if has_blocker:
        verdict = "blocked"
    elif has_major:
        verdict = "needs_revision"
    elif issues:
        verdict = "pass_with_notes"
    else:
        verdict = "pass"

    return {
        "verdict": verdict,
        "gate_passed": verdict in ("pass", "pass_with_notes"),
        "test_count": len(test_names),
        "assertion_count": total_asserts,
        "test_names": test_names,
        "empty_tests": empty_tests,
        "coverage_dimensions": {
            "happy_path": has_happy,
            "error_path": has_error,
            "boundary_cases": has_boundary,
        },
        "uncovered_targets": uncovered_targets,
        "issues": issues,
        "note": "本检查为静态测试质量评估，不代表测试已在目标环境中运行通过；实际运行结果以本地测试命令输出为准。",
        "summary": (
            f"测试质量门禁：{verdict}（{len(test_names)} 个用例，{total_asserts} 处断言，"
            f"异常覆盖={'是' if has_error else '否'}，边界覆盖={'是' if has_boundary else '否'}）。"
        ),
    }
