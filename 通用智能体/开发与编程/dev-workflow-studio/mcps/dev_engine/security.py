"""代码安全与可靠性确定性静态扫描引擎（Gate 2）。

设计原则：
1. 宁可漏报，不可误报：对注释行、环境变量读取、测试占位符与参数化 SQL 做显式豁免。
2. 优先使用 Python AST 解析准确语义；对非 Python 代码或语法片段回退到行级规则引擎。
3. 严禁执行被扫描代码，全程纯静态只读分析。
"""

from __future__ import annotations

import ast
import re

_SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2}

_SAFE_SECRET_HINTS = (
    "example",
    "sample",
    "dummy",
    "placeholder",
    "changeme",
    "your_",
    "<to_config",
    "xxx",
    "test_key",
    "fake_",
    "mock_",
    "replace_me",
)

_SECRET_VAR_RE = re.compile(
    r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|jwt[_-]?secret|db[_-]?password|password|passwd|private[_-]?key)\b",
    re.IGNORECASE,
)

_HARDCODED_SECRET_LINE_RE = re.compile(
    r"""(?ix)
    \b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|jwt[_-]?secret|db[_-]?password|password|passwd|private[_-]?key)\b
    \s*[:=]\s*
    (["'])([^"'\n]{6,})\1
    """
)

_KNOWN_KEY_PREFIX_RE = re.compile(
    r"""(["'])(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{25,})\1"""
)

_SQL_KEYWORDS_RE = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b", re.IGNORECASE)
_SQL_CONCAT_LINE_RE = re.compile(
    r"""(?ix)
    (?:execute|query|raw)\s*\(
    [^)\n]*(?:
        f["'][^"']*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^"']*\{[^}]+\}
        | ["'][^"']*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^"']*["']\s*(?:\+|%\s*\(?|\.format\()
        | `[^`]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^`]*\$\{[^}]+\}
    )
    """
)

_CMD_INJECTION_LINE_RE = re.compile(
    r"""(?x)
    (?:\bos\.system\s*\(|\bos\.popen\s*\(|\bsubprocess\.\w+\s*\([^)\n]*shell\s*=\s*True|\bchild_process\.exec\s*\()
    """
)

_EVAL_EXEC_LINE_RE = re.compile(r"""(?<!\.)\b(?:eval|exec)\s*\(""")
_UNSAFE_DESER_RE = re.compile(
    r"""(?x)
    (?:\bpickle\.loads?\s*\(|\bmarshal\.loads?\s*\(|\byaml\.load\s*\((?![^)\n]*SafeLoader))
    """
)
_WEAK_HASH_RE = re.compile(r"""\b(?:hashlib\.(?:md5|sha1)\s*\(|crypto\.createHash\s*\(\s*["'](?:md5|sha1)["']\s*\))""")
_TLS_NO_VERIFY_RE = re.compile(r"""\bverify\s*=\s*False\b|\brejectUnauthorized\s*:\s*false\b""")
_DEBUG_TRUE_RE = re.compile(r"""\b(?:app\.run|uvicorn\.run)\s*\([^)\n]*\bdebug\s*=\s*True|\bDEBUG\s*=\s*True\b""")
_BARE_EXCEPT_RE = re.compile(r"""^\s*except\s*:\s*(?:#.*)?$""")
_PATH_JOIN_UNCHECKED_RE = re.compile(
    r"""\bopen\s*\(\s*(?:f["'][^"']*\{[^}]+\}|os\.path\.join\s*\([^)\n]*(?:req|request|user|input|filename|path))""",
    re.IGNORECASE,
)


def _is_test_file(filename: str) -> bool:
    low = (filename or "").replace("\\", "/").lower()
    return (
        low.startswith("tests/")
        or "/tests/" in low
        or low.startswith("test_")
        or low.endswith("_test.py")
        or ".spec." in low
        or ".test." in low
    )


def _is_safe_placeholder(val: str) -> bool:
    low = val.strip().lower()
    if not low or low.startswith("$") or low.startswith("${"):
        return True
    return any(hint in low for hint in _SAFE_SECRET_HINTS)


def _is_comment_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("#") or stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*")


def _make_finding(
    rule_id: str,
    severity: str,
    line: int,
    title: str,
    evidence: str,
    fix: str,
    guideline: str,
    filename: str,
) -> dict:
    return {
        "rule_id": rule_id,
        "severity": severity,
        "file": filename,
        "line": line,
        "title": title,
        "evidence": evidence.strip()[:140],
        "fix": fix,
        "guideline": guideline,
    }


def _scan_python_ast(code: str, lines: list[str], filename: str, is_test: bool) -> tuple[list[dict], list[dict]]:
    """使用 Python AST 进行精准语义扫描，返回 (findings, exempted)。"""
    findings: list[dict] = []
    exempted: list[dict] = []
    tree = ast.parse(code)

    has_path_guard = ("resolve()" in code and ("is_relative_to" in code or "startswith(" in code or "commonpath" in code))

    for node in ast.walk(tree):
        # SEC-01: 硬编码密钥赋值
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                str_val = node.value.value
                for target in node.targets:
                    var_name = ""
                    if isinstance(target, ast.Name):
                        var_name = target.id
                    elif isinstance(target, ast.Attribute):
                        var_name = target.attr
                    if var_name and _SECRET_VAR_RE.search(var_name) and len(str_val) >= 6:
                        lineno = node.lineno
                        ev = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
                        if _is_safe_placeholder(str_val) or is_test:
                            exempted.append(
                                {
                                    "rule_id": "SEC-01",
                                    "line": lineno,
                                    "reason": "测试文件或示例占位值豁免（DEV-04-05）",
                                }
                            )
                        else:
                            findings.append(
                                _make_finding(
                                    "SEC-01",
                                    "blocker",
                                    lineno,
                                    "疑似硬编码敏感凭据/密钥",
                                    ev,
                                    f'改为从环境变量读取：os.environ["{var_name.upper()}"]',
                                    "DEV-04-01",
                                    filename,
                                )
                            )

        # 函数调用类安全规则
        if isinstance(node, ast.Call):
            lineno = getattr(node, "lineno", 1)
            ev = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
            func_name = ""
            attr_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                attr_name = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    func_name = f"{node.func.value.id}.{attr_name}"
                else:
                    func_name = attr_name

            # SEC-02: SQL 拼接注入（仅检查 JoinedStr / BinOp / .format 拼接 SQL，不误报参数化）
            if attr_name in ("execute", "executemany", "raw") and node.args:
                arg0 = node.args[0]
                is_dynamic = False
                raw_sql_text = ""
                if isinstance(arg0, ast.JoinedStr):
                    is_dynamic = True
                    raw_sql_text = "".join(
                        v.value for v in arg0.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    )
                elif isinstance(arg0, ast.BinOp) and isinstance(arg0.op, (ast.Add, ast.Mod)):
                    if isinstance(arg0.left, ast.Constant) and isinstance(arg0.left.value, str):
                        is_dynamic = True
                        raw_sql_text = arg0.left.value
                elif (
                    isinstance(arg0, ast.Call)
                    and isinstance(arg0.func, ast.Attribute)
                    and arg0.func.attr == "format"
                    and isinstance(arg0.func.value, ast.Constant)
                    and isinstance(arg0.func.value.value, str)
                ):
                    is_dynamic = True
                    raw_sql_text = arg0.func.value.value

                if is_dynamic and _SQL_KEYWORDS_RE.search(raw_sql_text):
                    findings.append(
                        _make_finding(
                            "SEC-02",
                            "blocker",
                            lineno,
                            "SQL 字符串拼接存在注入风险",
                            ev,
                            '使用参数化查询占位符，例如 cursor.execute("SELECT ... WHERE id = %s", (user_id,))',
                            "DEV-04-02",
                            filename,
                        )
                    )

            # SEC-03: 命令注入（os.system / os.popen / subprocess(..., shell=True)）
            if func_name in ("os.system", "os.popen"):
                findings.append(
                    _make_finding(
                        "SEC-03",
                        "blocker",
                        lineno,
                        f"使用 {func_name} 易引发命令注入",
                        ev,
                        "改用 subprocess.run([cmd, arg1], shell=False, check=True)",
                        "DEV-04-02",
                        filename,
                    )
                )
            elif func_name.startswith("subprocess.") or attr_name in ("Popen", "run", "call", "check_output", "check_call"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        findings.append(
                            _make_finding(
                                "SEC-03",
                                "blocker",
                                lineno,
                                "subprocess 开启 shell=True 存在命令注入风险",
                                ev,
                                "传入参数列表并设置 shell=False",
                                "DEV-04-02",
                                filename,
                            )
                        )

            # SEC-04: eval / exec 动态代码执行
            if func_name in ("eval", "exec"):
                findings.append(
                    _make_finding(
                        "SEC-04",
                        "blocker",
                        lineno,
                        f"调用 {func_name}() 存在任意代码执行风险",
                        ev,
                        "使用 ast.literal_eval / json.loads 或显式白名单映射替代",
                        "DEV-04-03",
                        filename,
                    )
                )

            # SEC-05: 不安全反序列化（pickle.load(s) / yaml.load 无 SafeLoader）
            if func_name in ("pickle.load", "pickle.loads", "marshal.load", "marshal.loads"):
                findings.append(
                    _make_finding(
                        "SEC-05",
                        "blocker",
                        lineno,
                        f"使用 {func_name} 反序列化不可信数据可执行任意代码",
                        ev,
                        "改用 json.loads 或带 Schema 校验的结构化格式",
                        "DEV-04-03",
                        filename,
                    )
                )
            elif func_name == "yaml.load":
                has_safe_loader = any(
                    kw.arg == "Loader" and ("SafeLoader" in ast.unparse(kw.value) or "CSafeLoader" in ast.unparse(kw.value))
                    for kw in node.keywords
                )
                if not has_safe_loader:
                    findings.append(
                        _make_finding(
                            "SEC-05",
                            "blocker",
                            lineno,
                            "yaml.load 未指定 SafeLoader 存在反序列化执行风险",
                            ev,
                            "改用 yaml.safe_load(data)",
                            "DEV-04-03",
                            filename,
                        )
                    )

            # SEC-06: 动态路径打开未做目录边界校验
            if func_name == "open" and node.args and not has_path_guard and not is_test:
                arg0 = node.args[0]
                if isinstance(arg0, ast.JoinedStr):
                    findings.append(
                        _make_finding(
                            "SEC-06",
                            "major",
                            lineno,
                            "使用动态拼接路径打开文件且未见目录边界校验",
                            ev,
                            "先使用 target = (BASE_DIR / name).resolve() 并断言 target.is_relative_to(BASE_DIR)",
                            "DEV-04-04",
                            filename,
                        )
                    )

            # SEC-08: 弱哈希（MD5 / SHA1）
            if func_name in ("hashlib.md5", "hashlib.sha1"):
                low_ev = ev.lower()
                if any(k in low_ev for k in ("pass", "pwd", "secret", "token", "auth")) or not ("usedforsecurity=false" in low_ev.replace(" ", "")):
                    sev = "major" if any(k in low_ev for k in ("pass", "pwd", "auth", "token")) else "minor"
                    findings.append(
                        _make_finding(
                            "SEC-08",
                            sev,
                            lineno,
                            f"使用弱哈希算法 {func_name}",
                            ev,
                            "密码场景使用 bcrypt/argon2/scrypt；完整性校验改用 hashlib.sha256",
                            "DEV-04-04",
                            filename,
                        )
                    )

            # SEC-09: 关闭 TLS 证书校验
            for kw in node.keywords:
                if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    findings.append(
                        _make_finding(
                            "SEC-09",
                            "major",
                            lineno,
                            "HTTP 请求关闭 TLS 证书校验（verify=False）",
                            ev,
                            "移除 verify=False 或显式指定受信任 CA 证书包路径",
                            "DEV-04-04",
                            filename,
                        )
                    )
                if kw.arg == "debug" and isinstance(kw.value, ast.Constant) and kw.value.value is True and not is_test:
                    findings.append(
                        _make_finding(
                            "SEC-10",
                            "minor",
                            lineno,
                            "服务启动参数硬编码 debug=True",
                            ev,
                            '通过环境变量控制：debug=os.getenv("APP_DEBUG", "false").lower() == "true"',
                            "DEV-04-05",
                            filename,
                        )
                    )

        # SEC-07: 裸 except 吞异常
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            lineno = node.lineno
            ev = lines[lineno - 1] if 0 < lineno <= len(lines) else "except:"
            findings.append(
                _make_finding(
                    "SEC-07",
                    "major",
                    lineno,
                    "裸 except: 会捕获 SystemExit/KeyboardInterrupt 并掩盖真实故障",
                    ev,
                    "捕获具体异常类型（如 except ValueError as exc:）并记录日志或返回结构化错误",
                    "DEV-04-05",
                    filename,
                )
            )

    # 额外行级检查：知名云/模型 API Key 前缀（如 sk-..., ghp_..., AKIA...）
    for idx, line in enumerate(lines, start=1):
        if _is_comment_line(line):
            continue
        m = _KNOWN_KEY_PREFIX_RE.search(line)
        if m and not _is_safe_placeholder(m.group(2)):
            if not any(f["rule_id"] == "SEC-01" and f["line"] == idx for f in findings):
                if is_test:
                    exempted.append({"rule_id": "SEC-01", "line": idx, "reason": "测试文件示例凭据豁免（DEV-04-05）"})
                else:
                    findings.append(
                        _make_finding(
                            "SEC-01",
                            "blocker",
                            idx,
                            "检测到疑似真实 API Key / Token 前缀硬编码",
                            line,
                            "立即撤销泄露密钥并改为环境变量注入",
                            "DEV-04-01",
                            filename,
                        )
                    )

    return findings, exempted


def _scan_generic_lines(code: str, lines: list[str], filename: str, is_test: bool) -> tuple[list[dict], list[dict]]:
    """非 Python 或语法不完整片段的确定性行级扫描。"""
    findings: list[dict] = []
    exempted: list[dict] = []

    for idx, line in enumerate(lines, start=1):
        if _is_comment_line(line):
            continue

        m_sec = _HARDCODED_SECRET_LINE_RE.search(line)
        if m_sec:
            val = m_sec.group(2)
            if _is_safe_placeholder(val) or is_test:
                exempted.append({"rule_id": "SEC-01", "line": idx, "reason": "测试文件或占位示例豁免（DEV-04-05）"})
            else:
                findings.append(
                    _make_finding(
                        "SEC-01",
                        "blocker",
                        idx,
                        "疑似硬编码敏感凭据/密钥",
                        line,
                        "改为从环境变量或密钥管理服务读取",
                        "DEV-04-01",
                        filename,
                    )
                )
        elif _KNOWN_KEY_PREFIX_RE.search(line):
            if is_test:
                exempted.append({"rule_id": "SEC-01", "line": idx, "reason": "测试文件示例凭据豁免（DEV-04-05）"})
            else:
                findings.append(
                    _make_finding(
                        "SEC-01",
                        "blocker",
                        idx,
                        "检测到疑似真实 API Key 前缀硬编码",
                        line,
                        "立即移除硬编码凭据并改为环境变量注入",
                        "DEV-04-01",
                        filename,
                    )
                )

        if _SQL_CONCAT_LINE_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-02",
                    "blocker",
                    idx,
                    "SQL 字符串拼接存在注入风险",
                    line,
                    "使用参数化查询占位符绑定变量",
                    "DEV-04-02",
                    filename,
                )
            )
        if _CMD_INJECTION_LINE_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-03",
                    "blocker",
                    idx,
                    "存在命令注入风险的 Shell 执行调用",
                    line,
                    "改用参数数组形式执行且关闭 shell 解释器",
                    "DEV-04-02",
                    filename,
                )
            )
        if _EVAL_EXEC_LINE_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-04",
                    "blocker",
                    idx,
                    "使用 eval/exec 存在任意代码执行风险",
                    line,
                    "改为安全解析器（JSON / 白名单映射）",
                    "DEV-04-03",
                    filename,
                )
            )
        if _UNSAFE_DESER_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-05",
                    "blocker",
                    idx,
                    "不安全的反序列化调用",
                    line,
                    "使用 json 或 yaml.safe_load 替代",
                    "DEV-04-03",
                    filename,
                )
            )
        if _PATH_JOIN_UNCHECKED_RE.search(line) and not is_test:
            findings.append(
                _make_finding(
                    "SEC-06",
                    "major",
                    idx,
                    "动态拼接文件路径打开文件，存在路径穿越风险",
                    line,
                    "解析绝对路径并校验目标位于允许根目录内",
                    "DEV-04-04",
                    filename,
                )
            )
        if _BARE_EXCEPT_RE.match(line):
            findings.append(
                _make_finding(
                    "SEC-07",
                    "major",
                    idx,
                    "裸 except: 吞并异常",
                    line,
                    "显式捕获具体异常类型并处理",
                    "DEV-04-05",
                    filename,
                )
            )
        if _WEAK_HASH_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-08",
                    "major",
                    idx,
                    "使用弱哈希算法（MD5/SHA1）",
                    line,
                    "密码使用 bcrypt/argon2，摘要改用 SHA-256",
                    "DEV-04-04",
                    filename,
                )
            )
        if _TLS_NO_VERIFY_RE.search(line):
            findings.append(
                _make_finding(
                    "SEC-09",
                    "major",
                    idx,
                    "关闭 TLS 证书校验",
                    line,
                    "开启默认证书校验或显式配置受信任 CA",
                    "DEV-04-04",
                    filename,
                )
            )
        if _DEBUG_TRUE_RE.search(line) and not is_test:
            findings.append(
                _make_finding(
                    "SEC-10",
                    "minor",
                    idx,
                    "硬编码开启 debug=True",
                    line,
                    "通过环境变量按运行环境开关调试模式",
                    "DEV-04-05",
                    filename,
                )
            )

    return findings, exempted


def scan_security(code: str, filename: str = "app.py", language: str = "python", strict: bool = False) -> dict:
    """门禁二：确定性安全与可靠性静态扫描。"""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code 不能为空，请传入待审查的源代码文本")

    lines = code.splitlines()
    is_test = _is_test_file(filename)
    lang = (language or "python").strip().lower()
    mode = "generic_regex"

    if lang in ("python", "py") or filename.endswith(".py"):
        try:
            findings, exempted = _scan_python_ast(code, lines, filename, is_test)
            mode = "python_ast"
        except SyntaxError:
            findings, exempted = _scan_generic_lines(code, lines, filename, is_test)
            mode = "python_regex_fallback"
    else:
        findings, exempted = _scan_generic_lines(code, lines, filename, is_test)

    # 去重（同文件同行同规则只报一次）并按严重度排序
    seen: set[tuple[str, int]] = set()
    deduped: list[dict] = []
    for f in findings:
        key = (f["rule_id"], f["line"])
        if key not in seen:
            seen.add(key)
            deduped.append(f)
    deduped.sort(key=lambda x: (_SEVERITY_ORDER.get(x["severity"], 9), x["line"], x["rule_id"]))

    counts = {
        "blocker": sum(1 for f in deduped if f["severity"] == "blocker"),
        "major": sum(1 for f in deduped if f["severity"] == "major"),
        "minor": sum(1 for f in deduped if f["severity"] == "minor"),
    }

    if counts["blocker"] > 0:
        verdict = "block"
    elif counts["major"] > 0 or (strict and counts["minor"] > 0):
        verdict = "needs_revision"
    elif counts["minor"] > 0:
        verdict = "pass_with_notes"
    else:
        verdict = "pass"

    return {
        "file": filename,
        "language": lang,
        "scan_mode": mode,
        "verdict": verdict,
        "gate_passed": counts["blocker"] == 0,
        "counts": counts,
        "findings": deduped,
        "exempted": exempted,
        "disclaimer": "本扫描为静态规则筛查，命中 0 条不等于绝对无安全漏洞，生产上线前仍需人工审计与依赖漏洞扫描。",
        "summary": (
            f"安全扫描（{mode}）：verdict={verdict}，"
            f"blocker={counts['blocker']} / major={counts['major']} / minor={counts['minor']}，"
            f"已豁免={len(exempted)}。"
        ),
    }
