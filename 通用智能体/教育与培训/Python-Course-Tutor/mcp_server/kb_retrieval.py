#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python 课程知识库检索引擎（零第三方依赖）。

职责：
  1. 读取 knowledge_base/manifest.json 与 6 篇原创 Markdown 文档；
  2. 按 "## " 章节切分为可检索段落；
  3. 用 BM25（中英混合 token：英文标识符 + 中文单字/bigram）打分；
  4. 每次命中都返回 sources（文档、章节、相对路径、稳定官方来源、原创标记）。

被 mcp_server/server.py（MCP 服务）与 tests/test_retrieval.py（离线测试）共同调用。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
MANIFEST = KB_DIR / "manifest.json"

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[\u4e00-\u9fff]+")
_HEADING_RE = re.compile(r"(?m)^##\s+")
_URL_RE = re.compile(r"https://[^\s)>]+")


def tokenize(text: str) -> list[str]:
    """英文/数字按词（小写），中文按单字 + 相邻 bigram，代码标识符保留。"""
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        s = m.group()
        if "\u4e00" <= s[0] <= "\u9fff":
            chars = list(s)
            tokens.extend(chars)
            tokens.extend("".join(chars[i : i + 2]) for i in range(len(chars) - 1))
        else:
            tokens.append(s.lower())
    return tokens


@dataclass
class Passage:
    doc_id: str
    title: str
    topic: str
    section: str
    text: str
    source_file: str
    references: list[str]
    keywords: list[str]
    tokens: list[str] = field(default_factory=list)


class KnowledgeBase:
    def __init__(self, kb_dir: Path | str = KB_DIR):
        self.kb_dir = Path(kb_dir)
        manifest = json.loads((self.kb_dir / "manifest.json").read_text(encoding="utf-8"))
        self.name = manifest["name"]
        self.version = manifest["version"]
        self.docs: dict[str, dict[str, Any]] = {}
        self.passages: list[Passage] = []
        self._build(manifest)
        self._build_idf()

    # ---------- 构建索引 ----------
    def _split_frontmatter(self, raw: str) -> str:
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                return parts[2]
        return raw

    def _build(self, manifest: dict[str, Any]) -> None:
        for doc in manifest["documents"]:
            path = self.kb_dir / doc["file"]
            raw = path.read_text(encoding="utf-8")
            body = self._split_frontmatter(raw)
            refs = list(doc.get("references", []))
            # 正文里的官方链接也纳入来源，保持与 manifest 一致
            for u in _URL_RE.findall(body):
                u = u.rstrip(".,;")
                if u not in refs:
                    refs.append(u)

            meta = {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "topic": doc["topic"],
                "keywords": list(doc.get("keywords", [])),
                "references": refs,
                "source_file": f"knowledge_base/{doc['file']}",
                "raw": raw,
            }
            self.docs[doc["doc_id"]] = meta

            chunks = _HEADING_RE.split(body)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                lines = chunk.splitlines()
                section = lines[0].strip().lstrip("# ").strip()
                text = "\n".join(lines[1:]).strip() or section
                p = Passage(
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    topic=doc["topic"],
                    section=section,
                    text=text,
                    source_file=meta["source_file"],
                    references=refs,
                    keywords=meta["keywords"],
                )
                # 标题/topic/keywords 加权重复，正文一次
                p.tokens = (
                    tokenize(p.title) * 2
                    + tokenize(p.section) * 2
                    + tokenize(p.topic) * 2
                    + tokenize(" ".join(p.keywords))
                    + tokenize(p.text)
                )
                self.passages.append(p)

    def _build_idf(self) -> None:
        n = max(len(self.passages), 1)
        df: Counter[str] = Counter()
        for p in self.passages:
            df.update(set(p.tokens))
        self.idf: dict[str, float] = {
            t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }
        self.avgdl = sum(len(p.tokens) for p in self.passages) / n

    # ---------- 检索 ----------
    def _score(self, q_tokens: list[str], p: Passage) -> float:
        """BM25 + 课程关键词加权。

        两个防"假命中"约束：
          1. 中文单字 token 降权（0.35）：避免「量 / 子 / 体」这类高频单字
             让完全无关的查询也拿到高分；
          2. 必须至少命中一个高信息量 token（中文 bigram 或英文/数字词），
             否则直接判 0 分 —— 保证"检索不到就如实说检索不到"。
          3. 长英文标识符（如 IndentationError / UnboundLocalError）额外加权 1.8，
             这类精确异常名比通用词更能定位到具体文档。
        """
        tf = Counter(p.tokens)
        dl = len(p.tokens) or 1
        k1, b = 1.5, 0.75
        score = 0.0
        strong_matched = 0
        for t in set(q_tokens):
            f = tf.get(t, 0)
            if not f:
                continue
            idf = self.idf.get(t, 1.0)
            contrib = idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
            is_cn_single = len(t) == 1 and "\u4e00" <= t[0] <= "\u9fff"
            if is_cn_single:
                contrib *= 0.35
            else:
                strong_matched += 1
                if len(t) >= 6 and t.isascii():
                    contrib *= 1.8
            score += contrib
        # keywords 显式命中加权（课程术语别名词典）
        kw = set(tokenize(" ".join(p.keywords)))
        for t in set(q_tokens) & kw:
            if len(t) == 1 and "\u4e00" <= t[0] <= "\u9fff":
                continue
            score += 0.6 * self.idf.get(t, 1.0)
            strong_matched += 1
        return score if strong_matched > 0 else 0.0

    def _snippet(self, p: Passage, q_tokens: list[str], width: int = 180) -> str:
        text = re.sub(r"\s+", " ", p.text).strip()
        lower = text.lower()
        pos = -1
        for t in sorted(set(q_tokens), key=len, reverse=True):
            if len(t) < 2:
                continue
            pos = lower.find(t.lower())
            if pos >= 0:
                break
        start = max(0, pos - 40) if pos >= 0 else 0
        snippet = text[start : start + width]
        return (("…" if start > 0 else "") + snippet + ("…" if start + width < len(text) else "")).strip()

    @staticmethod
    def _sources(p: Passage) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": p.doc_id,
                "title": p.title,
                "section": p.section,
                "source_file": p.source_file,
                "references": p.references,
                "origin": "original",
            }
        ]

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """返回命中段落，每条都带 sources；无命中返回空 hits（不抛异常）。"""
        top_k = max(1, min(int(top_k or 3), 5))
        q = tokenize(query or "")
        if not q:
            return {"query": query, "total_passages": len(self.passages), "hits": []}
        scored = [(self._score(q, p), i, p) for i, p in enumerate(self.passages)]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits, seen = [], set()
        for score, _, p in scored:
            key = (p.doc_id, p.section)
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                {
                    "doc_id": p.doc_id,
                    "title": p.title,
                    "topic": p.topic,
                    "section": p.section,
                    "score": round(score, 4),
                    "snippet": self._snippet(p, q),
                    "sources": self._sources(p),
                }
            )
            if len(hits) >= top_k:
                break
        return {
            "query": query,
            "total_passages": len(self.passages),
            "returned": len(hits),
            "hits": hits,
        }

    def get_doc(self, doc_id: str) -> dict[str, Any]:
        meta = self.docs.get(doc_id)
        if not meta:
            return {
                "doc_id": doc_id,
                "found": False,
                "available": sorted(self.docs.keys()),
                "sources": [],
            }
        return {
            "doc_id": doc_id,
            "found": True,
            "title": meta["title"],
            "topic": meta["topic"],
            "content": meta["raw"],
            "sources": [
                {
                    "doc_id": doc_id,
                    "title": meta["title"],
                    "section": "全文",
                    "source_file": meta["source_file"],
                    "references": meta["references"],
                    "origin": "original",
                }
            ],
        }

    def list_topics(self) -> dict[str, Any]:
        return {
            "knowledge_base": self.name,
            "version": self.version,
            "document_count": len(self.docs),
            "topics": [
                {
                    "doc_id": d["doc_id"],
                    "topic": d["topic"],
                    "title": d["title"],
                    "source_file": d["source_file"],
                    "references": d["references"],
                }
                for d in self.docs.values()
            ],
        }


if __name__ == "__main__":
    # 简易 CLI：python kb_retrieval.py "默认参数为什么共享"
    import sys

    kb = KnowledgeBase()
    print(json.dumps(kb.search(" ".join(sys.argv[1:]) or "变量类型"), ensure_ascii=False, indent=2))
