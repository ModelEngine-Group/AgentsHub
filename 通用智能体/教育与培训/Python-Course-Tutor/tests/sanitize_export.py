#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把平台正式导出的 course_agent_export.json 脱敏为可提交的 agent.json。"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = json.loads((ROOT / "tests" / "_raw_export.json").read_text(encoding="utf-8"))

# 1) 清空租户标识
for a in src.get("agent_info", {}).values():
    a["tenant_id"] = ""
    if a.get("author"):
        a["author"] = "Community Contributor"

# 2) MCP URL 中的本机/内网地址替换为导入者需自行填写的占位符
for m in src.get("mcp_info", []):
    m["mcp_url"] = "<YOUR_PYTHON_COURSE_MCP_URL>"

# 3) 顶层 agent_id 不携带本地数据库主键语义
src["agent_id"] = 0

out = ROOT / "agent.json"
s = json.dumps(src, ensure_ascii=False, indent=2)
out.write_text(s, encoding="utf-8")

# 4) 脱敏后扫描（只报命中与否）
patterns = {
    "真实密钥特征": r"(tvly-[A-Za-z0-9]|sk-[A-Za-z0-9]{16,}|[?&](?:key|apiKey|tavilyApiKey|token)=[A-Za-z0-9]{8,})",
    "内网/本机地址": r"(host\.docker\.internal|192\.168\.|127\.0\.0\.1)",
    "非空 tenant_id": r'"tenant_id"\s*:\s*"[^"]+"',
}
print("脱敏输出:", out, f"({len(s)} 字符)")
for name, pat in patterns.items():
    hits = re.findall(pat, s, re.I)
    print(f"  {name}: {'命中 ' + str(len(hits)) if hits else '0 命中'}")
print("  mcp_url:", [m["mcp_url"] for m in src["mcp_info"]])
print("  tenant_id:", [a["tenant_id"] for a in src["agent_info"].values()])
