#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线验证套件（零第三方依赖，仅标准库）。

覆盖范围：
  A. 知识库完整性与稳定来源
  B. 10 个有意义的检索用例（含溯源校验）
  C. get_course_doc / list_course_topics / 边界行为
  D. MCP stdio 协议往返（initialize / tools/list / tools/call）
  E. MCP HTTP 传输往返（health / initialize / tools/call / SSE）
  F. Skill 包与全项目脱敏扫描

输出：stdout 明细 + tests/test_results.json（机器可读证据）
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mcp_server"))
from kb_retrieval import KnowledgeBase  # noqa: E402

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"test": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


# ---------------- A. 知识库完整性 ----------------
kb = KnowledgeBase()
manifest = json.loads((ROOT / "knowledge_base" / "manifest.json").read_text(encoding="utf-8"))

check("A1 知识库加载 6 篇文档", len(kb.docs) == 6, f"实际 {len(kb.docs)} 篇")
check("A2 章节切分产生可检索段落", len(kb.passages) >= 30, f"实际 {len(kb.passages)} 个段落")
check("A3 manifest 与加载结果一致", set(kb.docs) == {d["doc_id"] for d in manifest["documents"]})
check(
    "A4 每篇文档都有稳定官方来源",
    all(len(d["references"]) >= 2 and all(u.startswith("https://") for u in d["references"]) for d in kb.docs.values()),
    f"来源总数 {sum(len(d['references']) for d in kb.docs.values())}",
)
check(
    "A5 每个来源 URL 为 docs.python.org / peps.python.org 稳定域",
    all(
        re.match(r"https://(docs\.python\.org|peps\.python\.org)/", u)
        for d in kb.docs.values()
        for u in d["references"]
    ),
)
check(
    "A6 知识库文件真实存在且可读",
    all((ROOT / d["source_file"]).is_file() for d in kb.docs.values()),
)

# ---------------- B. 检索用例（10 个） ----------------
CASES = [
    ("B01 变量与 input 类型转换", "input() 读进来的数字为什么不能加 1，怎么转 int", "KB-01"),
    ("B02 变量是名字绑定", "x = 5 再 x = '5' 是修改同一个对象吗，None 怎么判断", "KB-01"),
    ("B03 循环 range 与 break", "for 循环 range(5) 为什么没有 5，break 和 continue 区别", "KB-02"),
    ("B04 条件分支只执行一个", "if elif 两个条件都成立会执行两段代码吗，缩进报错", "KB-02"),
    ("B05 函数默认参数陷阱", "函数默认参数写成 buf=[] 为什么第二次还有上次数据", "KB-03"),
    ("B06 返回值与作用域", "函数没写 return 返回什么，什么时候必须写 global", "KB-03"),
    ("B07 列表 sort 返回 None", "list.sort() 之后变量变成 None，列表怎么浅拷贝", "KB-04"),
    ("B08 字典取值与元组", "字典取不存在的键怎么不报错，列表和元组区别", "KB-04"),
    ("B09 异常与文件", "int('abc') 报 ValueError 怎么捕获，为什么用 with open", "KB-05"),
    ("B10 常见错误与调试", "IndentationError 和 NameError 怎么看 traceback 调试", "KB-06"),
]

for label, query, expect in CASES:
    r = kb.search(query, top_k=3)
    top1 = r["hits"][0]["doc_id"] if r["hits"] else None
    check(label, top1 == expect, f"top1={top1}, 期望={expect}, 命中数={r['returned']}")

# 溯源校验（对每个检索用例的所有命中）
all_hits = [h for _, q, _ in CASES for h in kb.search(q, top_k=3)["hits"]]
check(
    "B11 所有命中都带 sources 且含 source_file/references/origin",
    all(
        h["sources"]
        and h["sources"][0]["source_file"].startswith("knowledge_base/")
        and h["sources"][0]["references"]
        and h["sources"][0]["origin"] == "original"
        for h in all_hits
    ),
    f"校验 {len(all_hits)} 条命中",
)
check(
    "B12 命中来源文件均真实存在",
    all((ROOT / h["sources"][0]["source_file"]).is_file() for h in all_hits),
)
def _snippet_in_doc(hit) -> bool:
    """真实校验：命中片段（去掉首尾省略号与空白）确实是对应文档原文的子串。"""
    core = re.sub(r"\s+", "", hit["snippet"].strip("…"))
    raw = re.sub(r"\s+", "", kb.get_doc(hit["doc_id"])["content"])
    # 取片段中间连续 24 字作为探针，避免边界处的截断影响
    probe = core[12:36] if len(core) > 48 else core[:16]
    return bool(probe) and probe in raw


check(
    "B13 命中片段确实来自对应文档原文",
    all(_snippet_in_doc(h) for h in all_hits),
    f"逐条校验 {len(all_hits)} 条命中的片段原文归属",
)

# ---------------- C. 边界与其它工具 ----------------
d = kb.get_doc("KB-03")
check("C1 get_course_doc 返回全文", d["found"] and "默认参数" in d["content"] and "参考来源" in d["content"])
check("C2 get_course_doc 未知编号不抛异常", kb.get_doc("KB-99")["found"] is False)
t = kb.list_topics()
check("C3 list_course_topics 返回 6 个主题", t["document_count"] == 6 and len(t["topics"]) == 6)
empty = kb.search("量子拓扑绝缘体超导比特", top_k=3)
check("C4 无关查询返回空结果而非编造", empty["hits"] == [], f"returned={empty['returned']}")
check("C5 top_k 上限被遵守", len(kb.search("变量 类型 函数 列表 异常 错误", top_k=5)["hits"]) <= 5)
check("C6 空查询不崩溃", kb.search("", top_k=3)["hits"] == [])

# ---------------- D. MCP stdio 协议 ----------------
def stdio_rpc(proc, msg):
    proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    return json.loads(line) if line.strip() else None


@contextmanager
def stdio_server():
    p = subprocess.Popen(
        [sys.executable, str(ROOT / "mcp_server" / "server.py"), "--transport", "stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", cwd=str(ROOT / "mcp_server"),
    )
    try:
        yield p
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


try:
    with stdio_server() as p:
        init = stdio_rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "offline-test", "version": "1.0"}}})
        check("D1 MCP initialize 握手", init and init["result"]["serverInfo"]["name"] == "python-course-kb", f"protocol={init['result']['protocolVersion'] if init else 'N/A'}")
        lst = stdio_rpc(p, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = [x["name"] for x in lst["result"]["tools"]] if lst else []
        check("D2 MCP tools/list 暴露 3 个工具", names == ["search_course_kb", "get_course_doc", "list_course_topics"], f"{names}")
        call = stdio_rpc(p, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_course_kb", "arguments": {"query": "默认参数 可变对象", "top_k": 2}}})
        sc = call["result"]["structuredContent"] if call else {}
        check("D3 MCP tools/call 返回带来源检索结果", bool(sc.get("hits")) and sc["hits"][0]["doc_id"] == "KB-03" and bool(sc["hits"][0]["sources"]), f"top1={sc['hits'][0]['doc_id'] if sc.get('hits') else 'N/A'}")
        check("D4 MCP text 内容包含官方来源 URL", "https://docs.python.org" in call["result"]["content"][0]["text"])
        doc = stdio_rpc(p, {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_course_doc", "arguments": {"doc_id": "KB-05"}}})
        check("D5 MCP get_course_doc 返回全文与来源", "with open" in doc["result"]["content"][0]["text"] and bool(doc["result"]["structuredContent"]["sources"]))
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        p.stdin.flush()
        ping = stdio_rpc(p, {"jsonrpc": "2.0", "id": 5, "method": "ping"})
        check("D6 notification 不阻塞后续 ping", ping is not None and ping.get("result") == {})
except Exception as exc:
    check("D0 MCP stdio 会话可启动", False, f"{type(exc).__name__}: {exc}")

# ---------------- E. MCP HTTP 传输 ----------------
PORT = 18765
BASE = f"http://127.0.0.1:{PORT}"


def http_get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_rpc(msg, sse=False):
    req = urllib.request.Request(
        BASE + "/mcp", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream" if sse else "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw.split("data: ", 1)[1].strip()) if sse else json.loads(raw)


http_proc = None
try:
    http_proc = subprocess.Popen(
        [sys.executable, str(ROOT / "mcp_server" / "server.py"), "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(ROOT / "mcp_server"),
    )
    ready = False
    for _ in range(40):
        try:
            s, body = http_get("/health")
            ready = s == 200 and body["documents"] == 6 and len(body["tools"]) == 3
            if ready:
                break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.15)
    check("E1 HTTP 服务启动且 /health 正常", ready, f"port={PORT}, indexed={body.get('indexed_passages') if ready else 'N/A'}")
    if ready:
        init = http_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        check("E2 HTTP initialize 握手", init["result"]["serverInfo"]["name"] == "python-course-kb")
        call = http_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search_course_kb", "arguments": {"query": "IndentationError 缩进", "top_k": 2}}})
        hits = call["result"]["structuredContent"]["hits"]
        check("E3 HTTP tools/call 命中 KB-06 且带来源", bool(hits) and hits[0]["doc_id"] == "KB-06" and bool(hits[0]["sources"][0]["references"]))
        sse = http_rpc({"jsonrpc": "2.0", "id": 3, "method": "ping"}, sse=True)
        check("E4 HTTP SSE 响应格式可解析", sse.get("result") == {})
except Exception as exc:
    check("E0 MCP HTTP 会话", False, f"{type(exc).__name__}: {exc}")
finally:
    if http_proc:
        http_proc.terminate()
        try:
            http_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            http_proc.kill()

# ---------------- F. Skill 包与脱敏扫描 ----------------
zip_path = ROOT / "skills" / "python-course-tutor.zip"
check("F1 Skill 上传 zip 存在", zip_path.is_file(), f"{zip_path.stat().st_size if zip_path.exists() else 0} bytes")
if zip_path.is_file():
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        check("F2 zip 内含 SKILL.md 与参考资料", "python-course-tutor/SKILL.md" in names and any("references/" in n for n in names), f"{len(names)} 个条目")
        skill_md = z.read("python-course-tutor/SKILL.md").decode("utf-8")
        check("F3 SKILL.md 含合法 frontmatter", skill_md.startswith("---") and "name: python-course-tutor" in skill_md)
        check("F4 zip 无损坏条目", z.testzip() is None)

# 全项目敏感串扫描（只报命中与否，不输出内容）
SECRET_PAT = re.compile(r"(tvly-[A-Za-z0-9]|sk-[A-Za-z0-9]{16,}|[?&](?:key|apiKey|tavilyApiKey|token)=[A-Za-z0-9]{8,})", re.I)
leaks = []
for p in ROOT.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".md", ".json", ".py", ".txt", ".zip", ".yml", ".yaml"}:
        if p.suffix.lower() == ".zip":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if SECRET_PAT.search(txt):
            leaks.append(p.name)
check("F5 全项目无真实密钥/令牌特征", not leaks, f"命中文件: {leaks}" if leaks else "0 命中")

# ---------------- G. 协议兼容（版本协商 / UTF-8 / 非法输入 / 参数校验） ----------------
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("srv", ROOT / "mcp_server" / "server.py")
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)

check(
    "G1 服务端支持版本列表与平台 SDK 一致",
    srv.SUPPORTED_PROTOCOL_VERSIONS == ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"],
    f"{srv.SUPPORTED_PROTOCOL_VERSIONS}",
)
check(
    "G2 平台客户端 LATEST(2025-11-25) 被回显而非降级",
    srv.negotiate_protocol("2025-11-25") == "2025-11-25",
)
check(
    "G3 未知/缺失版本回退到 2025-03-26（Streamable HTTP 起始版）",
    srv.negotiate_protocol("1999-01-01") == "2025-03-26" and srv.negotiate_protocol(None) == "2025-03-26",
)
check(
    "G4 initialize 返回版本可被平台客户端校验通过",
    srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})["result"]["protocolVersion"]
    in srv.SUPPORTED_PROTOCOL_VERSIONS,
    "平台 mcp/client/session.py 会检查该值",
)
check(
    "G5 不再固定返回 2024-11-05",
    srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]["protocolVersion"] != "2024-11-05",
)

# UTF-8 stdin：直接喂字节，验证中文查询不乱码、返回 UTF-8 字节
utf8_line = json.dumps(
    {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "search_course_kb", "arguments": {"query": "默认参数 可变对象"}}},
    ensure_ascii=False,
).encode("utf-8")
resp_utf8 = srv.process_bytes(utf8_line)
check(
    "G6 process_bytes 处理 UTF-8 中文查询",
    resp_utf8 and resp_utf8["result"]["structuredContent"]["hits"][0]["doc_id"] == "KB-03",
)
check(
    "G7 非 UTF-8 字节返回 -32700 parse error",
    srv.process_bytes(b"\xff\xfe\x00")["error"]["code"] == -32700,
)
check(
    "G8 非法 JSON 返回 -32700",
    srv.process_bytes(b"{not json")["error"]["code"] == -32700,
)
check(
    "G9 缺 jsonrpc 字段返回 -32600 Invalid Request",
    srv.handle_message({"id": 1, "method": "ping"})["error"]["code"] == -32600,
)
check(
    "G10 非对象（批量请求）返回 -32600",
    srv.handle_message([{"jsonrpc": "2.0", "id": 1, "method": "ping"}])["error"]["code"] == -32600,
)
check(
    "G11 未知方法返回 -32601",
    srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "does/not/exist"})["error"]["code"] == -32601,
)
check(
    "G12 通知（无 id）不产生响应",
    srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None,
)
check(
    "G13 tools/call 未知工具返回 -32602",
    srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "no_such_tool"}})["error"]["code"] == -32602,
)

bad_args = [
    ({"query": ""}, "query 空串"),
    ({"query": 123}, "query 非字符串"),
    ({"query": "变量", "top_k": 0}, "top_k=0"),
    ({"query": "变量", "top_k": 99}, "top_k=99"),
    ({"query": "变量", "top_k": "3"}, "top_k 字符串"),
    ({"query": "变量", "extra": 1}, "多余参数"),
]
ok_args = all(srv.validate_tool_arguments("search_course_kb", a) is not None for a, _ in bad_args)
check("G14 search_course_kb 拒绝 6 类非法参数", ok_args, f"{len(bad_args)} 组")
check(
    "G15 合法参数通过校验",
    srv.validate_tool_arguments("search_course_kb", {"query": "变量", "top_k": 3}) is None
    and srv.validate_tool_arguments("get_course_doc", {"doc_id": "KB-03"}) is None
    and srv.validate_tool_arguments("list_course_topics", {}) is None,
)
check(
    "G16 doc_id 格式校验",
    srv.validate_tool_arguments("get_course_doc", {"doc_id": "../../etc/passwd"}) is not None
    and srv.validate_tool_arguments("get_course_doc", {"doc_id": "KB-99"}) is None,
)
bad_call = srv.handle_message(
    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_course_kb", "arguments": {"query": ""}}}
)
check(
    "G17 参数错误以 isError=True 返回而非抛异常",
    bad_call["result"]["isError"] is True and "invalid_arguments" in bad_call["result"]["structuredContent"].get("error", ""),
)

# ---------------- 汇总 ----------------
passed = sum(1 for r in RESULTS if r["status"] == "PASS")
failed = [r for r in RESULTS if r["status"] == "FAIL"]
report = {
    "project": "Nexent-Python-Course-Assistant",
    "executed_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    "python": sys.version.split()[0],
    "platform": sys.platform,
    "root": str(ROOT),
    "total": len(RESULTS),
    "passed": passed,
    "failed": len(failed),
    "results": RESULTS,
}
out = ROOT / "tests" / "test_results.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n===== 汇总: {passed}/{len(RESULTS)} PASS, {len(failed)} FAIL =====")
print(f"证据文件: {out}")
sys.exit(1 if failed else 0)
