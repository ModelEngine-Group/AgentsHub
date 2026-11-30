"""校园事务智能体包回归测试：python -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcps"))

from campus_affairs_engine import (  # noqa: E402
    check_material_list,
    get_office_info,
    get_process_steps,
    load_points,
    locate_service_topic,
    render_service_card,
)


class KnowledgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.points = load_points()

    def test_point_count_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.points), 30)
        ids = [p["id"] for p in self.points]
        self.assertEqual(len(ids), len(set(ids)))

    def test_required_fields(self) -> None:
        required = {"id", "chapter", "title", "page", "keywords", "summary", "key_points",
                    "mistake", "hints", "answer", "department", "location", "office_hour", "materials"}
        for point in self.points:
            with self.subTest(point=point.get("id")):
                self.assertTrue(required.issubset(point))

    def test_chapter_files(self) -> None:
        self.assertEqual(len(list((ROOT / "knowledge").glob("0[1-5]-*.md"))), 5)

    def test_processes(self) -> None:
        data = json.loads((ROOT / "knowledge" / "processes.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["processes"]), 8)
        self.assertTrue(all(len(p["steps"]) >= 3 for p in data["processes"]))


class ToolTests(unittest.TestCase):
    def test_locate_known_and_unknown(self) -> None:
        known = locate_service_topic("校园卡 丢失 补办")
        self.assertEqual(known["results"][0]["id"], "XY-04-02")
        self.assertEqual(locate_service_topic("量子物理 黑洞 熵")["total"], 0)

    def test_office_info(self) -> None:
        info = get_office_info("XY-05-01")
        self.assertIn("演示数据", info["note"])
        self.assertIn("模拟", info["department"])
        self.assertIn("error", get_office_info("XY-99-99"))

    def test_materials(self) -> None:
        result = check_material_list("XY-03-02")
        self.assertGreaterEqual(len(result["materials"]), 2)
        self.assertEqual(result["common_gaps"][0], next(p["mistake"] for p in load_points() if p["id"] == "XY-03-02"))

    def test_process_steps(self) -> None:
        self.assertGreaterEqual(len(get_process_steps(topic_id="XY-05-01")["steps"]), 3)
        self.assertEqual(get_process_steps(name="校园卡")["topic_id"], "XY-04-02")
        self.assertIn("error", get_process_steps(topic_id="XY-01-01"))

    def test_render_card(self) -> None:
        self.assertFalse(render_service_card({})["ok"])
        card = render_service_card({
            "topic_id": "XY-04-02", "question": "卡丢了", "first_step": "先挂失",
            "materials": ["学号", "挂失记录"], "evidence": "第4章，第109页", "next_step": "查看流程",
        })
        self.assertTrue(card["ok"])
        self.assertIn("以学校官方通知为准", card["markdown"])


class PackageTests(unittest.TestCase):
    def test_agent_schema(self) -> None:
        data = json.loads((ROOT / "agent.json").read_text(encoding="utf-8"))
        agent = data["agent_info"][str(data["agent_id"])]
        self.assertEqual(agent["display_name"], "重邮校园事务服务助手")
        self.assertEqual(agent["author"], "重邮 2026214559")
        self.assertIn("campus-service-guide", agent["skill_names"])
        self.assertEqual(len(agent["tools"]), 6)
        self.assertEqual(data["mcp_info"][0]["mcp_server_name"], "cqupt_campus_affairs")

    def test_skill_zip(self) -> None:
        zip_path = ROOT / "skills" / "campus-service-guide.zip"
        self.assertTrue(zip_path.exists())
        with zipfile.ZipFile(zip_path) as zf:
            self.assertIn("campus-service-guide/SKILL.md", zf.namelist())
            self.assertIn("演示数据", zf.read("campus-service-guide/SKILL.md").decode("utf-8"))

    def test_demo(self) -> None:
        demo = ROOT / "demo"
        for name in ("index.html", "styles.css", "app.js", "data.js"):
            self.assertTrue((demo / name).exists(), name)
        html = (demo / "index.html").read_text(encoding="utf-8")
        self.assertIn("workbuddy-analytics", html)
        self.assertIn("校园事务", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
