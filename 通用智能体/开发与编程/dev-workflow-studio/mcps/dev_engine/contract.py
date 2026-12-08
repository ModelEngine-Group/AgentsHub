"""契约—代码—文档三方一致性校验（Gate 3 上半部分）。"""

from __future__ import annotations

import re

_HTTP_CONTRACT_RE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\s+(/[A-Za-z0-9_\-/{}:.]+)", re.IGNORECASE)

# 识别 FastAPI / Flask / Express / Gin 风格路由声明
_PY_ROUTE_RE = re.compile(
    r"""@\w+\.(get|post|put|patch|delete)\s*\(\s*["'](/[A-Za-z0-9_\-/{}:.<>]+)["']""",
    re.IGNORECASE,
)
_FLASK_ROUTE_RE = re.compile(
    r"""@\w+\.route\s*\(\s*["'](/[A-Za-z0-9_\-/{}:.<>]+)["'][^)]*methods\s*=\s*\[([^\]]+)\]""",
    re.IGNORECASE,
)
_JS_GO_ROUTE_RE = re.compile(
    r"""\.\s*(get|post|put|patch|delete|GET|POST|PUT|PATCH|DELETE)\s*\(\s*["'`](/?[A-Za-z0-9_\-/{}:.]+)["'`]"""
)
_PARAM_NORM_RE = re.compile(r"\{[^}]+\}|<[^>]+>|:[A-Za-z_][A-Za-z0-9_]*")


def _normalize_path(path: str) -> str:
    """将 /api/tasks/{task_id}、/api/tasks/:id、/api/tasks/<int:id> 统一归一化为 /api/tasks/{param}。"""
    p = (path or "").strip()
    if not p.startswith("/"):
        p = "/" + p
    p = p.rstrip("/") or "/"
    return _PARAM_NORM_RE.sub("{param}", p)


def _parse_contracts(contracts: list) -> list[tuple[str, str, str]]:
    """返回 [(METHOD, norm_path, raw_str)] 或 [("FN", name, raw_str)]。"""
    parsed: list[tuple[str, str, str]] = []
    for item in contracts:
        if isinstance(item, dict):
            m = str(item.get("method", "")).strip().upper()
            p = str(item.get("path", "")).strip()
            if m and p:
                parsed.append((m, _normalize_path(p), f"{m} {p}"))
            elif item.get("name"):
                nm = str(item["name"]).strip()
                parsed.append(("FN", nm, nm))
        elif isinstance(item, str) and item.strip():
            s = item.strip()
            m_http = _HTTP_CONTRACT_RE.search(s)
            if m_http:
                method = m_http.group(1).upper()
                path = m_http.group(2)
                parsed.append((method, _normalize_path(path), f"{method} {path}"))
            else:
                parsed.append(("FN", s, s))
    return parsed


def _extract_code_endpoints(code: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for m in _PY_ROUTE_RE.finditer(code):
        found.add((m.group(1).upper(), _normalize_path(m.group(2))))
    for m in _FLASK_ROUTE_RE.finditer(code):
        path = _normalize_path(m.group(1))
        methods_raw = re.findall(r"""["'](GET|POST|PUT|PATCH|DELETE)["']""", m.group(2), re.IGNORECASE)
        for meth in methods_raw:
            found.add((meth.upper(), path))
    for m in _JS_GO_ROUTE_RE.finditer(code):
        path_raw = m.group(2)
        if "/" in path_raw:
            found.add((m.group(1).upper(), _normalize_path(path_raw)))
    return found


def _extract_doc_endpoints(docs: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for m in _HTTP_CONTRACT_RE.finditer(docs or ""):
        found.add((m.group(1).upper(), _normalize_path(m.group(2))))
    return found


def check_contract_alignment(
    contracts: list,
    code: str,
    docs: str = "",
    entities: list[str] | None = None,
) -> dict:
    """门禁三（上）：核验架构契约、核心源码与项目文档三方一致性。

    - 检查每个契约接口/函数是否已在代码中实现；
    - 检查代码中实现的接口是否漏写进文档；
    - 检查文档中声明的接口是否存在于代码（防文档幻觉）；
    - 若传入 entities（核心实体/模型/配置键），核验代码与文档是否均覆盖。
    """
    if not isinstance(contracts, list) or len(contracts) == 0:
        raise ValueError("contracts 不能为空数组，请传入架构设计的接口或函数契约列表")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code 不能为空")

    parsed = _parse_contracts(contracts)
    code_eps = _extract_code_endpoints(code)
    doc_eps = _extract_doc_endpoints(docs) if docs else set()

    issues: list[dict] = []
    matched_in_code = 0
    matched_in_docs = 0

    expected_http: set[tuple[str, str]] = set()

    for kind, target, raw in parsed:
        if kind == "FN":
            fn_present = bool(re.search(rf"\b(?:def|function|func|class)\s+{re.escape(target)}\b", code))
            if fn_present:
                matched_in_code += 1
            else:
                issues.append(
                    {
                        "category": "契约未实现",
                        "severity": "blocker",
                        "target": raw,
                        "detail": f"架构契约定义了 `{raw}`，但在提交的源码中未找到对应函数/类定义",
                        "guideline": "DEV-06-01",
                    }
                )
            if docs:
                if target in docs:
                    matched_in_docs += 1
                else:
                    issues.append(
                        {
                            "category": "文档漏写契约",
                            "severity": "major",
                            "target": raw,
                            "detail": f"文档中未提及核心契约 `{raw}`",
                            "guideline": "DEV-06-01",
                        }
                    )
        else:
            key = (kind, target)
            expected_http.add(key)
            if key in code_eps:
                matched_in_code += 1
            else:
                issues.append(
                    {
                        "category": "接口契约未实现",
                        "severity": "blocker",
                        "target": raw,
                        "detail": f"架构契约声明了 `{raw}`，但源码路由中未找到该接口（请核对 HTTP 方法与路径）",
                        "guideline": "DEV-06-01",
                    }
                )
            if docs:
                if key in doc_eps:
                    matched_in_docs += 1
                else:
                    issues.append(
                        {
                            "category": "文档漏写接口",
                            "severity": "major",
                            "target": raw,
                            "detail": f"契约接口 `{raw}` 未出现在项目文档/API 说明中",
                            "guideline": "DEV-06-01",
                        }
                    )

    # 代码里多出来的未登记路由（提示级）
    if expected_http:
        undocumented_in_spec = sorted(code_eps - expected_http)
        for meth, pth in undocumented_in_spec:
            issues.append(
                {
                    "category": "超出契约的额外接口",
                    "severity": "minor",
                    "target": f"{meth} {pth}",
                    "detail": f"源码实现了 `{meth} {pth}`，但未列入架构契约清单，请同步更新规格或移除冗余路由",
                    "guideline": "DEV-02-02",
                }
            )

        # 文档里写了但代码根本没实现的“幻觉接口”
        if docs:
            phantom_in_docs = sorted(doc_eps - code_eps)
            for meth, pth in phantom_in_docs:
                issues.append(
                    {
                        "category": "文档接口与代码不符",
                        "severity": "major",
                        "target": f"{meth} {pth}",
                        "detail": f"文档宣称存在 `{meth} {pth}`，但源码中未检测到该路由实现",
                        "guideline": "DEV-06-01",
                    }
                )

    # 实体覆盖检查
    missing_entities: list[dict] = []
    for ent in entities or []:
        if not isinstance(ent, str) or not ent.strip():
            continue
        e = ent.strip()
        in_code = e in code
        in_doc = (e in docs) if docs else True
        if not in_code:
            missing_entities.append({"entity": e, "missing_in": "code"})
            issues.append(
                {
                    "category": "核心实体缺失",
                    "severity": "major",
                    "target": e,
                    "detail": f"核心实体/模型 `{e}` 未出现在源码中",
                    "guideline": "DEV-06-01",
                }
            )
        if docs and not in_doc:
            missing_entities.append({"entity": e, "missing_in": "docs"})
            issues.append(
                {
                    "category": "文档缺失实体",
                    "severity": "minor",
                    "target": e,
                    "detail": f"核心实体/模型 `{e}` 未出现在文档说明中",
                    "guideline": "DEV-06-01",
                }
            )

    # README 基础四要素检查（若传入了 docs）
    doc_check = None
    if docs:
        has_install = bool(re.search(r"pip\s+install|npm\s+install|pnpm\s+install|go\s+mod|安装|依赖", docs, re.IGNORECASE))
        has_run = bool(re.search(r"uvicorn|python\s+|npm\s+run|go\s+run|启动|运行", docs, re.IGNORECASE))
        has_test = bool(re.search(r"pytest|unittest|vitest|jest|go\s+test|测试|selftest", docs, re.IGNORECASE))
        doc_check = {
            "has_install_steps": has_install,
            "has_run_steps": has_run,
            "has_test_steps": has_test,
        }
        if not (has_install and has_run):
            issues.append(
                {
                    "category": "部署文档不完整",
                    "severity": "minor",
                    "target": "README",
                    "detail": "文档缺少明确的安装依赖或启动运行命令（DEV-06-02）",
                    "guideline": "DEV-06-02",
                }
            )

    code_cov = round(matched_in_code / len(parsed), 2)
    doc_cov = round(matched_in_docs / len(parsed), 2) if docs else None

    has_blocker = any(i["severity"] == "blocker" for i in issues)
    has_major = any(i["severity"] == "major" for i in issues)

    if has_blocker or has_major:
        verdict = "needs_fix"
    elif issues:
        verdict = "pass_with_notes"
    else:
        verdict = "pass"

    return {
        "verdict": verdict,
        "gate_passed": verdict != "needs_fix",
        "contract_count": len(parsed),
        "code_coverage": code_cov,
        "doc_coverage": doc_cov,
        "detected_code_endpoints": [f"{m} {p}" for m, p in sorted(code_eps)],
        "detected_doc_endpoints": [f"{m} {p}" for m, p in sorted(doc_eps)],
        "doc_completeness": doc_check,
        "issues": issues,
        "summary": (
            f"契约一致性检查：{verdict}（契约代码覆盖率 {int(code_cov * 100)}%"
            + (f"，文档覆盖率 {int(doc_cov * 100)}%" if doc_cov is not None else "")
            + f"，发现 {len(issues)} 项差异）。"
        ),
    }
