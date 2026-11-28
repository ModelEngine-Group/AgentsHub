#!/usr/bin/env python3
"""从 knowledge/index.json 生成讲义 Markdown、演示站数据与 Skill 上传包。

用法：python tools/build_assets.py
"""

from __future__ import annotations

import json
import zipfile
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "knowledge" / "index.json"
PROCESSES = ROOT / "knowledge" / "processes.json"
KNOWLEDGE_DIR = ROOT / "knowledge"
DEMO_DIR = ROOT / "demo"
SKILL_SRC = ROOT / "skills" / "campus-service-guide" / "SKILL.md"
SKILL_ZIP = ROOT / "skills" / "campus-service-guide.zip"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def render_point(point: dict) -> str:
    lines = [
        f"### {point['id']} {point['title']}",
        "",
        f"**出处**：{point['chapter']}，模拟手册第 {point['page']} 页（演示数据）",
        "",
        point["summary"],
        "",
        "**要点**：",
    ]
    lines.extend(f"- {item}" for item in point["key_points"])
    lines.extend(
        [
            "",
            f"**常见误区**：{point['mistake']}",
            "",
            "**引导问题**：",
        ]
    )
    lines.extend(f"{i}. {hint}" for i, hint in enumerate(point["hints"], 1))
    lines.extend(
        [
            "",
            f"**承办部门**：{point['department']} · {point['location']} · {point['office_hour']}（模拟）",
            "",
            "**材料清单**：",
        ]
    )
    lines.extend(f"- {item}" for item in point["materials"])
    lines.extend(["", f"**参考结论**：{point['answer']}", ""])
    return "\n".join(lines)


def build_markdown(data: dict) -> None:
    chapters: OrderedDict[str, list] = OrderedDict()
    for point in data["points"]:
        chapters.setdefault(point["chapter"], []).append(point)

    readme = [
        "# 校园事务知识库使用说明",
        "",
        data["course"]["note"],
        "",
        "## 文件组织",
        "",
        "- `index.json`：30 个事务点的结构化索引，MCP 与演示站共用，是唯一数据源。",
        "- `processes.json`：常见事项的分步流程，供 `get_process_steps` 工具读取。",
        "- `01-*.md` ~ `05-*.md`：按章节生成的可读手册，供人工审阅与知识库导入。",
        "",
        "## 编号规则",
        "",
        "`XY-章号-序号`。例如 `XY-04-02` 表示第 4 章第 2 个事务点。",
        "",
        "## 导入 Nexent 知识库",
        "",
        "1. 新建知识库，建议命名为 `cqupt-campus-affairs`。",
        "2. 上传 `01-*.md` ~ `05-*.md` 与 `processes.json`。",
        "3. 把平台返回的知识库 ID 填入 `agent.json` 的 `knowledge_base_search.params.index_names`。",
        "",
        "## 引用规范",
        "",
        "回答必须包含编号、章节页码、模拟标注与「以学校官方通知为准」提示。",
        "",
    ]
    (KNOWLEDGE_DIR / "00-使用说明.md").write_text("\n".join(readme), encoding="utf-8")

    for idx, (chapter, points) in enumerate(chapters.items(), 1):
        safe = "".join(c if c not in '\\/:*?"<>|' else "-" for c in chapter).replace(" ", "")
        lines = [f"# {chapter}", "", f"共 {len(points)} 个事务点。", ""]
        for point in points:
            lines.append(render_point(point))
        (KNOWLEDGE_DIR / f"{idx:02d}-{safe}.md").write_text("\n".join(lines), encoding="utf-8")


def build_demo_data(data: dict, process_data: dict) -> None:
    payload = {
        "course": data["course"],
        "points": data["points"],
        "processes": process_data["processes"],
    }
    content = (
        "/* 由 tools/build_assets.py 从 knowledge/ 生成，请勿手改 */\n"
        "window.CAMPUS_DATA = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n"
    )
    (DEMO_DIR / "data.js").write_text(content, encoding="utf-8")


def build_skill_zip() -> None:
    with zipfile.ZipFile(SKILL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(SKILL_SRC, "campus-service-guide/SKILL.md")


def main() -> None:
    data = load_json(INDEX)
    process_data = load_json(PROCESSES)
    build_markdown(data)
    build_demo_data(data, process_data)
    build_skill_zip()
    print(f"事务点：{len(data['points'])} 个，流程：{len(process_data['processes'])} 条")
    print(f"章节：{len(set(p['chapter'] for p in data['points']))} 章")


if __name__ == "__main__":
    main()
