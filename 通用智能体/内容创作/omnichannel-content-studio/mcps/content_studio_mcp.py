#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全渠道内容分发工作室 —— MCP Server。

暴露 8 个确定性工具，供 1 个主控智能体与 4 个子智能体按职责调用：

===================  ==========================================
工具                  主要使用方
===================  ==========================================
locate_playbook       全部（检索方法论条目 CD-xx-xx）
check_brief           主控、选题策划（改写前的门禁）
check_platform_spec   平台改写、脚本、审核
score_title           平台改写、脚本
check_compliance      平台改写、脚本、审核
estimate_reading      平台改写、脚本、审核
check_consistency     主控、审核（跨平台）
render_distribution_card  主控、审核（汇总）
===================  ==========================================

运行方式
--------
    python content_studio_mcp.py --selftest          # 不依赖 mcp 包的自检
    python content_studio_mcp.py                     # stdio（默认）
    python content_studio_mcp.py --transport http --port 8772
    python content_studio_mcp.py --transport sse --port 8772

依赖：mcp>=1.2.0,<2（见 requirements.txt）。仅 --selftest 与纯逻辑调用不需要该依赖。
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from content_engine import (  # noqa: E402
    check_brief as _check_brief,
    check_compliance as _check_compliance,
    check_consistency as _check_consistency,
    check_spec as _check_spec,
    estimate_duration as _estimate_duration,
    list_platforms as _list_platforms,
    locate_playbook as _locate_playbook,
    render_distribution_card as _render_card,
    score_title as _score_title,
)

SERVER_NAME = "content_studio"
DEFAULT_PORT = 8772


def _guard(fn):
    """把异常转成结构化错误，避免 MCP 调用直接崩掉整轮对话。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            return {"error": str(exc), "error_type": "invalid_argument"}
        except Exception as exc:  # pragma: no cover - 兜底
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": "internal",
                "hint": "请检查参数结构；若为表达式解析类错误，请改用纯文本传入",
            }

    return wrapper


# ---------------------------------------------------------------------------
# 1. 方法论检索
# ---------------------------------------------------------------------------

@_guard
def locate_playbook(query: str, limit: int = 3) -> dict:
    """按关键词、章节号或条目编号检索内容创作方法论，返回 CD-xx-xx 编号。

    改写、评分前应先调用，拿到编号后按编号检索知识库，回答时引用编号。
    """
    return _locate_playbook(query, limit)


# ---------------------------------------------------------------------------
# 2. 选题简报门禁
# ---------------------------------------------------------------------------

@_guard
def check_brief(brief: dict) -> dict:
    """校验选题简报是否齐备，未齐时不应进入改写。

    brief 需含：target_audience（目标人群）、core_message（核心主张）、
    supporting_points（支撑点，2 条以上）、cta（行动引导）、differentiator（差异点）。
    """
    if not isinstance(brief, dict):
        return {"error": "brief 必须是对象，包含 target_audience 等字段", "error_type": "invalid_argument"}
    return _check_brief(brief)


# ---------------------------------------------------------------------------
# 3. 平台体例校验
# ---------------------------------------------------------------------------

@_guard
def check_platform_spec(platform: str, title: str = "", body: str = "", tags: list | None = None) -> dict:
    """按目标平台校验标题长度、正文字数、标签数量与结构要素。

    平台可用中文或英文：公众号/小红书/知乎/抖音/B站，或 wechat/xiaohongshu/zhihu/douyin/bilibili。
    返回 verdict（pass / pass_with_notes / needs_revision / block）与逐条问题。
    """
    return _check_spec(platform, title=title, body=body, tags=tags)


# ---------------------------------------------------------------------------
# 4. 标题评分
# ---------------------------------------------------------------------------

@_guard
def score_title(title: str, platform: str = "wechat", keyword: str = "") -> dict:
    """给标题打分（0–100），列出六个维度的得分证据与改法。

    分值只反映可复核的结构特征（长度、具体度、结构力、价值承诺、空泛度、关键词前置），
    不代表内容质量；80 分以上仍需确认标题与正文一致。
    """
    return _score_title(title, platform, keyword)


# ---------------------------------------------------------------------------
# 5. 合规检测
# ---------------------------------------------------------------------------

@_guard
def check_compliance(text: str, strict: bool = False) -> dict:
    """扫描绝对化用语、虚假承诺、功效与收益宣称、平台外导流等风险。

    每处命中给出等级（block / warn / info）、法条归属、上下文与改写建议。
    本工具为筛查提示，不构成法律意见。
    """
    return _check_compliance(text, strict=strict)


# ---------------------------------------------------------------------------
# 6. 跨平台一致性
# ---------------------------------------------------------------------------

@_guard
def check_consistency(
    variants: dict,
    entities: list | None = None,
    key_message: str = "",
    cta: str = "",
) -> dict:
    """核验多平台版本的一致性：实体是否都出现、核心信息覆盖率、数值差异、错别字变体。

    variants 形如 {"wechat": {"title": "...", "body": "..."}, "xiaohongshu": {...}}。
    数值差异只报「出现在哪些平台」，不判断哪个对——事实以原始稿件为准。
    """
    if not isinstance(variants, dict):
        return {"error": "variants 必须是对象：{平台: {title, body}}", "error_type": "invalid_argument"}
    return _check_consistency(variants, entities=entities, key_message=key_message, cta=cta)


# ---------------------------------------------------------------------------
# 7. 时长估算
# ---------------------------------------------------------------------------

@_guard
def estimate_reading(text: str, platform: str = "douyin", mode: str = "speech") -> dict:
    """估算口播或阅读时长。mode 取 speech（口播，260 字/分）或 reading（图文阅读）。

    用于判断脚本是否超时、长文是否需要拆分会话。实际时长受语速、停顿与画面影响。
    """
    if mode not in ("speech", "reading"):
        return {"error": "mode 只能是 speech 或 reading", "error_type": "invalid_argument"}
    return _estimate_duration(text, platform, mode)


# ---------------------------------------------------------------------------
# 8. 交付卡片
# ---------------------------------------------------------------------------

@_guard
def render_distribution_card(rows: list, consistency: dict | None = None, brief: dict | None = None) -> dict:
    """把各平台的检查结果汇总成一张交付卡片（markdown）。

    rows 每项可含 platform、title_chars、body_chars、spec_verdict、spec_issues、
    compliance_verdict、compliance_hits、title_score。卡片只汇总，不新增判断。
    """
    if not isinstance(rows, list):
        return {"error": "rows 必须是数组", "error_type": "invalid_argument"}
    return _render_card(rows, consistency=consistency, brief=brief)


@_guard
def list_channels() -> dict:
    """列出支持的渠道及其规格摘要，用于和用户确认目标平台。"""
    return {
        "channels": _list_platforms(),
        "note": "规格为社区通行经验值，非平台官方硬限制",
    }


TOOL_FUNCS = [
    locate_playbook,
    check_brief,
    check_platform_spec,
    score_title,
    check_compliance,
    check_consistency,
    estimate_reading,
    render_distribution_card,
    list_channels,
]


# ---------------------------------------------------------------------------
# 服务构建
# ---------------------------------------------------------------------------

def build_server(port: int = DEFAULT_PORT):
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.transport_security import TransportSecuritySettings
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "当前安装的 mcp 版本不含 FastMCP。mcp 2.x 已将其更名为 MCPServer 且参数有变，"
            "本服务按 mcp 1.x 的 API 编写。请执行：pip install 'mcp>=1.2.0,<2'，"
            "或按 requirements.txt 安装。原始错误：" + str(exc)
        ) from exc

    mcp = FastMCP(
        SERVER_NAME,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                f"127.0.0.1:{port}",
                f"localhost:{port}",
                f"content-studio:{port}",
                f"{SERVER_NAME}:{port}",
            ],
            allowed_origins=[],
        ),
    )

    for fn in TOOL_FUNCS:
        mcp.tool()(fn)

    return mcp


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------

def _selftest() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    # 1 方法论检索
    r = locate_playbook("标题 评分", 2)
    check("locate_playbook 命中", r["matched"] >= 1 and r["results"][0]["code"].startswith("CD-"), r["summary"][:60])

    # 2 简报门禁：缺项应阻断
    r = check_brief({"target_audience": "", "core_message": "x"})
    check("check_brief 缺项阻断", r["verdict"] == "blocked", r["summary"])

    # 3 简报齐备应放行
    r = check_brief(
        {
            "target_audience": "刚接手投放的 0–2 年运营",
            "core_message": "停投前先做归因分解，否则无法判断是素材还是人群问题",
            "supporting_points": ["某账户 A/B 测试 3 组素材", "行业均值对比", "归因漏斗拆解示例"],
            "cta": "评论区回复「归因」领取模板",
            "differentiator": "基于 12 个账户的实操复盘",
        }
    )
    check("check_brief 齐备放行", r["verdict"] == "ready", r["summary"])

    # 4 体例：超长标题应拦下
    r = check_platform_spec("xiaohongshu", title="这是一个明显超过二十个字的小红书标题用来测试上限判断逻辑是否有效", body="正文" * 100)
    check("check_platform_spec 拦超长标题", r["verdict"] == "block" and any(i["field"] == "title" for i in r["issues"]), r["summary"])

    # 5 合规：绝对化用语
    r = check_compliance("全网最低价，效果最好")
    check("check_compliance 命中绝对化", r["verdict"] == "block" and r["counts"]["block"] >= 1, r["summary"])

    # 6 合规：豁免不应误报
    r = check_compliance("最后总结：第一步先做数据清理，最近三天数据稳定")
    check("check_compliance 豁免正常", r["verdict"] == "pass", str([h["word"] for h in r["hits"]]))

    # 7 一致性：错别字与缺失
    r = check_consistency(
        {"wechat": {"body": "轻氧净水器 1299 元"}, "xiaohongshu": {"body": "轻养净水器 1299 元"}},
        entities=["轻氧净水器"],
    )
    check("check_consistency 识别变体", any(i["category"] == "疑似错别字" for i in r["issues"]), r["summary"])

    # 8 时长
    r = estimate_reading("这是一句口播。" * 60, "douyin", "speech")
    check("estimate_reading 口播", 50 <= r["seconds"] <= 90, f"{r['units']} 单位 → {r['duration']}")

    # 9 卡片
    r = render_distribution_card(
        [
            {"platform": "wechat", "title_chars": 18, "body_chars": 1500, "spec_verdict": "pass", "compliance_verdict": "pass", "title_score": 82},
            {"platform": "xiaohongshu", "title_chars": 14, "body_chars": 420, "spec_verdict": "needs_revision", "compliance_verdict": "block", "title_score": 66},
        ]
    )
    check("render_distribution_card 汇总", r["status"] == "needs_fix" and "全渠道交付检查" in r["markdown"], r["status"])

    # 10 参数容错
    r = check_platform_spec("微博", title="t", body="b")
    check("未知平台返回结构化错误", r.get("error_type") == "invalid_argument", str(r.get("error"))[:50])

    # 11 渠道清单
    r = list_channels()
    check("list_channels", len(r["channels"]) == 5, f"{len(r['channels'])} 个渠道")

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    print(f"\nselftest: {passed}/{total} 通过")
    if passed < total:
        print("存在未通过项，请修复后再提交。")
        return 1
    print(f"工具数：{len(TOOL_FUNCS)}，断言数：{total}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="全渠道内容分发工作室 MCP Server")
    parser.add_argument("--selftest", action="store_true", help="运行自检（不依赖 mcp 包）")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse", "http"], help="传输方式")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP/SSE 端口，默认 {DEFAULT_PORT}")
    args = parser.parse_args()

    if args.selftest:
        return _selftest()

    mcp = build_server(args.port)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    elif args.transport == "sse":
        mcp.settings.port = args.port
        mcp.run(transport="sse")
    else:
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except SystemExit:
        raise
    except Exception:  # pragma: no cover
        traceback.print_exc()
        sys.exit(1)
