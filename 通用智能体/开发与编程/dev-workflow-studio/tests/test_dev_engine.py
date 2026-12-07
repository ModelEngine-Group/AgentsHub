"""全流程项目开发工作室 —— 零依赖内核与资产一致性单元测试套件。"""

from __future__ import annotations

import json
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mcps"))

import dev_workflow_mcp as mcp_srv  # noqa: E402
from dev_engine import (  # noqa: E402
    TOPICS,
    check_code_quality,
    check_contract_alignment,
    check_spec_completeness,
    check_test_plan,
    estimate_effort,
    list_stacks,
    locate_guideline,
    render_delivery_card,
    scan_security,
)
from dev_engine.stacks import resolve_stack  # noqa: E402


class TestStacksAndTopics(unittest.TestCase):
    def test_list_stacks_returns_five(self):
        stacks = list_stacks()
        self.assertEqual(len(stacks), 5)
        ids = {s["id"] for s in stacks}
        self.assertIn("python-fastapi", ids)
        self.assertIn("go-gin", ids)

    def test_resolve_stack_aliases(self):
        self.assertEqual(resolve_stack("fastapi")["id"], "python-fastapi")
        self.assertEqual(resolve_stack("React")["id"], "ts-react-web")
        self.assertIsNone(resolve_stack("unknown-stack-xyz"))

    def test_locate_guideline_exact_code(self):
        res = locate_guideline("DEV-04-02", limit=2)
        self.assertGreaterEqual(res["matched"], 1)
        self.assertEqual(res["results"][0]["code"], "DEV-04-02")

    def test_locate_guideline_chapter_and_keywords(self):
        res = locate_guideline("第5章 空壳测试 断言", limit=3)
        codes = [r["code"] for r in res["results"]]
        self.assertIn("DEV-05-02", codes)

    def test_locate_guideline_empty_raises(self):
        with self.assertRaises(ValueError):
            locate_guideline("   ")

    def test_locate_guideline_unmatched_returns_zero(self):
        res = locate_guideline("量子跃迁超光速引擎")
        self.assertEqual(res["matched"], 0)
        self.assertEqual(res["results"], [])

    def test_knowledge_headings_match_topics(self):
        """防止知识库漂移：topics.py 中每条 DEV-xx-xx 必须在对应讲义中以 ## DEV-xx-xx 命中。"""
        kb_dir = ROOT / "knowledge"
        for topic in TOPICS:
            md_path = kb_dir / f"{topic['chapter']}.md"
            self.assertTrue(md_path.exists(), f"缺少知识库文件：{md_path.name}")
            content = md_path.read_text(encoding="utf-8")
            heading_prefix = f"## {topic['code']}"
            self.assertIn(heading_prefix, content, f"{md_path.name} 缺少标题 {heading_prefix}")


class TestSpecAndEffort(unittest.TestCase):
    def test_spec_blocked_when_missing_or_placeholder(self):
        res = check_spec_completeness(
            {
                "project_name": "Demo",
                "target_users": "待定",
                "core_features": ["TBD"],
                "tech_stack": "暂无",
            }
        )
        self.assertEqual(res["verdict"], "blocked")
        self.assertFalse(res["gate_passed"])
        self.assertEqual(len(res["missing_core"]), 3)
        self.assertTrue(res["suggested_next_question"])

    def test_spec_needs_completion_when_missing_arch_details(self):
        res = check_spec_completeness(
            {
                "project_name": "CampusHub",
                "target_users": "高校项目小组 5-20 人",
                "core_features": ["创建任务", "状态流转"],
                "tech_stack": "python-fastapi",
            }
        )
        self.assertEqual(res["verdict"], "needs_completion")
        self.assertEqual(res["matched_stack"], "python-fastapi")

    def test_spec_ready_with_dict_contracts(self):
        res = check_spec_completeness(
            {
                "project_name": "CampusHub",
                "target_users": "高校项目小组",
                "core_features": ["创建任务", "查询任务"],
                "tech_stack": "fastapi",
                "modules": ["api/routes", "services/task_service"],
                "api_contracts": [
                    {"method": "POST", "path": "/api/tasks"},
                    {"method": "GET", "path": "/api/tasks/{id}"},
                ],
                "non_functional": ["JWT 鉴权"],
            }
        )
        self.assertEqual(res["verdict"], "ready")
        self.assertTrue(res["gate_passed"])

    def test_estimate_effort_valid_and_invalid(self):
        res = estimate_effort(module_count=4, endpoint_count=6, complexity="high", has_auth=True, has_database=True)
        self.assertGreater(res["total_hours"], 30)
        self.assertEqual(len(res["breakdown"]), 4)
        with self.assertRaises(ValueError):
            estimate_effort(module_count=0)
        with self.assertRaises(ValueError):
            estimate_effort(module_count=2, complexity="extreme")


class TestSecurityScanner(unittest.TestCase):
    def test_sec01_hardcoded_secret_and_known_prefix(self):
        code = 'JWT_SECRET = "super_real_prod_secret_value"\nTOKEN = "sk-1234567890abcdef12345678"\n'
        res = scan_security(code, filename="app/config.py")
        self.assertEqual(res["verdict"], "block")
        rules = [f["rule_id"] for f in res["findings"]]
        self.assertEqual(rules.count("SEC-01"), 2)

    def test_sec01_exempts_placeholder_and_test_file(self):
        code = 'API_KEY = "your_example_api_key_here"\n'
        res = scan_security(code, filename="app/config.py")
        self.assertEqual(res["verdict"], "pass")
        self.assertEqual(len(res["exempted"]), 1)

        code_test = 'API_KEY = "prod_like_secret_99887766"\n'
        res_t = scan_security(code_test, filename="tests/test_login.py")
        self.assertEqual(res_t["verdict"], "pass")
        self.assertEqual(len(res_t["exempted"]), 1)

    def test_sec02_sql_injection_vs_parameterized(self):
        bad = 'def q(c, u):\n    c.execute(f"DELETE FROM users WHERE name = {u}")\n'
        res_bad = scan_security(bad, filename="app/db.py")
        self.assertEqual(res_bad["verdict"], "block")
        self.assertEqual(res_bad["findings"][0]["rule_id"], "SEC-02")

        good = 'def q(c, u):\n    c.execute("DELETE FROM users WHERE name = %s", (u,))\n'
        res_good = scan_security(good, filename="app/db.py")
        self.assertEqual(res_good["verdict"], "pass")

    def test_sec03_sec04_sec05_blockers(self):
        code = (
            "import os, pickle, subprocess, yaml\n"
            "def bad(x):\n"
            "    os.system(x)\n"
            "    subprocess.run(x, shell=True)\n"
            "    eval(x)\n"
            "    pickle.loads(b'abc')\n"
            "    yaml.load(x)\n"
        )
        res = scan_security(code, filename="app/danger.py")
        found_rules = {f["rule_id"] for f in res["findings"]}
        self.assertTrue({"SEC-03", "SEC-04", "SEC-05"}.issubset(found_rules))
        self.assertEqual(res["verdict"], "block")

    def test_yaml_safe_loader_passes(self):
        code = "import yaml\ndef ok(raw: str):\n    return yaml.load(raw, Loader=yaml.SafeLoader)\n"
        res = scan_security(code, filename="app/cfg.py")
        self.assertEqual(res["verdict"], "pass")

    def test_sec06_sec07_sec08_sec09_sec10(self):
        code = (
            "import hashlib, requests\n"
            "def f(name, pwd):\n"
            "    try:\n"
            "        data = open(f'/tmp/{name}').read()\n"
            "        h = hashlib.md5(pwd.encode()).hexdigest()\n"
            "        requests.get('https://api.example.com', verify=False)\n"
            "        app.run(debug=True)\n"
            "    except:\n"
            "        pass\n"
        )
        res = scan_security(code, filename="app/misc.py")
        found = {f["rule_id"] for f in res["findings"]}
        self.assertTrue({"SEC-06", "SEC-07", "SEC-08", "SEC-09", "SEC-10"}.issubset(found))
        self.assertEqual(res["verdict"], "needs_revision")

    def test_generic_js_scan_ignores_comments(self):
        code = (
            "// const api_key = 'sk-1234567890abcdef12345678';\n"
            "const res = db.query(`SELECT * FROM orders WHERE id = ${req.params.id}`);\n"
        )
        res = scan_security(code, filename="src/order.ts", language="typescript")
        self.assertEqual(res["scan_mode"], "generic_regex")
        self.assertEqual(res["verdict"], "block")
        self.assertEqual([f["rule_id"] for f in res["findings"]], ["SEC-02"])


class TestCodeQuality(unittest.TestCase):
    def test_syntax_error_blocks(self):
        res = check_code_quality("def broken(:\n    pass\n", filename="bad.py")
        self.assertEqual(res["verdict"], "block")
        self.assertFalse(res["syntax_valid"])

    def test_detects_long_complex_many_param_func(self):
        body = "\n".join(f"    if a == {i}: x += {i}" for i in range(12))
        extra = "\n".join("    x += 1" for _ in range(42))
        code = f"def giant(a, b, c, d, e, f, g):\n    x = 0\n{body}\n{extra}\n    return x\n"
        res = check_code_quality(code, filename="giant.py")
        codes = {i["code"] for i in res["issues"]}
        self.assertTrue({"QUAL-01", "QUAL-02", "QUAL-03"}.issubset(codes))
        self.assertEqual(res["verdict"], "needs_revision")

    def test_clean_typed_documented_code_passes(self):
        code = (
            "def add(a: int, b: int) -> int:\n"
            '    """两数相加。"""\n'
            "    return a + b\n\n"
            "def sub(a: int, b: int) -> int:\n"
            '    """两数相减。"""\n'
            "    return a - b\n"
        )
        res = check_code_quality(code, filename="math_ops.py")
        self.assertEqual(res["verdict"], "pass")
        self.assertEqual(res["metrics"]["type_hint_coverage"], 1.0)
        self.assertEqual(res["metrics"]["docstring_coverage"], 1.0)


class TestContractAndTests(unittest.TestCase):
    def test_contract_missing_in_code_blocks(self):
        res = check_contract_alignment(
            ["POST /api/tasks", "DELETE /api/tasks/{id}"],
            '@app.post("/api/tasks")\ndef create(): pass\n',
        )
        self.assertEqual(res["verdict"], "needs_fix")
        self.assertEqual(res["code_coverage"], 0.5)
        self.assertTrue(any(i["category"] == "接口契约未实现" for i in res["issues"]))

    def test_contract_function_and_entity_alignment(self):
        code = "class TaskItem:\n    pass\ndef score_task(item: TaskItem) -> int:\n    return 1\n"
        docs = "# Tool\n`pip install -r requirements.txt`\n`python app.py`\n`pytest`\nTaskItem & score_task\n"
        res = check_contract_alignment(["score_task"], code, docs, entities=["TaskItem"])
        self.assertEqual(res["verdict"], "pass")

    def test_test_plan_detects_flaky_and_missing_target(self):
        tcode = (
            "import time\n"
            "def test_ok():\n    time.sleep(1)\n    assert foo() == 1\n"
            "def test_invalid():\n    assert True\n"
            "def test_empty():\n    assert True\n"
        )
        res = check_test_plan(tcode, target_functions=["foo", "bar"])
        codes = {i["code"] for i in res["issues"]}
        self.assertIn("TEST-06", codes)
        self.assertIn("TEST-08", codes)
        self.assertEqual(res["verdict"], "needs_revision")

    def test_test_plan_js_support(self):
        js_test = (
            "test('create task happy', () => { expect(createTask('a')).toBeDefined(); });\n"
            "test('create task invalid error', () => { expect(() => createTask('')).toThrow(); });\n"
            "test('create task empty boundary', () => { expect(listTasks(0)).toEqual([]); });\n"
        )
        res = check_test_plan(js_test, language="typescript")
        self.assertEqual(res["verdict"], "pass")
        self.assertEqual(res["test_count"], 3)


class TestDeliveryCard(unittest.TestCase):
    def test_missing_gate_forces_needs_fix(self):
        card = render_delivery_card("Demo", spec={"verdict": "ready", "summary": "ok"})
        self.assertEqual(card["status"], "needs_fix")
        self.assertGreaterEqual(card["blocker_count"], 3)

    def test_ready_with_notes(self):
        ok = {"verdict": "pass", "summary": "ok"}
        card = render_delivery_card(
            "Demo",
            spec={"verdict": "ready", "summary": "ok"},
            quality={"verdict": "pass_with_notes", "summary": "1 minor"},
            security=ok,
            contract=ok,
            testing=ok,
        )
        self.assertEqual(card["status"], "ready_with_notes")
        self.assertEqual(card["warning_count"], 1)


class TestPackageIntegrityAndEvaluations(unittest.TestCase):
    def test_agent_json_schema_and_tool_bindings(self):
        agent_path = ROOT / "agent.json"
        data = json.loads(agent_path.read_text(encoding="utf-8"))
        self.assertEqual(data["agent_id"], 0)
        info = data["agent_info"]
        self.assertEqual(set(info.keys()), {"0", "1", "2", "3", "4"})
        self.assertTrue(info["0"]["is_main_agent"])
        self.assertEqual(info["0"]["managed_agents"], [1, 2, 3, 4])

        mcp_tool_names = {fn.__name__ for fn in mcp_srv.TOOL_FUNCS}
        for aid, cfg in info.items():
            self.assertEqual(cfg["author"], "chenghuan72")
            self.assertEqual(cfg["model_ids"], [])
            self.assertEqual(cfg["skill_names"], ["dev-workflow-playbook"])
            if aid != "0":
                self.assertFalse(cfg["is_main_agent"])
                self.assertEqual(cfg["managed_agents"], [])
            for tool in cfg["tools"]:
                self.assertIn(tool["name"], mcp_tool_names, f"未知工具：{tool['name']}")
                self.assertEqual(tool["usage"], "dev_workflow")
                # inputs 必须是合法 JSON Schema 字符串
                parsed_inputs = json.loads(tool["inputs"])
                self.assertIsInstance(parsed_inputs, dict)

    def test_skill_zip_layout(self):
        zp = ROOT / "skills" / "dev-workflow-playbook.zip"
        self.assertTrue(zp.exists())
        with zipfile.ZipFile(zp, "r") as zf:
            self.assertEqual(zf.namelist(), ["dev-workflow-playbook/SKILL.md"])

    def test_evaluation_cases_all_pass(self):
        cases_path = ROOT / "evaluation" / "cases.json"
        payload = json.loads(cases_path.read_text(encoding="utf-8"))
        tool_map = {fn.__name__: fn for fn in mcp_srv.TOOL_FUNCS}

        for case in payload["cases"]:
            fn = tool_map[case["tool"]]
            actual = fn(**case["args"])
            for k, expected_val in case["expect"].items():
                self.assertEqual(
                    actual.get(k),
                    expected_val,
                    f"评估用例 {case['id']} ({case['name']}) 失败：字段 {k} 期望 {expected_val}，实际 {actual.get(k)}",
                )


if __name__ == "__main__":
    unittest.main()
