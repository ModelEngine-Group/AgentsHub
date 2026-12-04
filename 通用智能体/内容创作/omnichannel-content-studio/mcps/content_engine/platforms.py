# -*- coding: utf-8 -*-
"""平台规格库与稿件体例校验。

设计原则
--------
1. 全部数值标注为「社区通行经验值」，不是平台官方硬限制。平台规则会变，
   把经验值说成硬性规定会误导使用者，因此每个返回值都带 ``spec_source``。
2. 只做可确定性判定的检查（字数、标签数、段落结构、必备要素），
   不做「这段写得好不好」这类无法复核的判断。
3. 检查项分三级：``block``（不合规或明显超标，必须改）、
   ``warn``（偏离经验区间，建议改）、``info``（信息提示，可保留）。
"""

from __future__ import annotations

import re
from typing import Iterable

SPEC_SOURCE = "社区通行经验值，非平台官方硬限制，平台规则变动后需自行复核"


# ---------------------------------------------------------------------------
# 平台定义
# ---------------------------------------------------------------------------

PLATFORMS: dict[str, dict] = {
    "wechat": {
        "display": "微信公众号",
        "aliases": ["公众号", "微信", "wechat", "mp", "服务号", "订阅号"],
        "body_chars": {"min": 800, "sweet": [1200, 3000], "max": 5000},
        "title_chars": {"min": 8, "sweet": [12, 22], "max": 64},
        "title_display_chars": 20,
        "summary_chars": 120,
        "tags": {"min": 0, "max": 3, "note": "公众号以合集/话题为主，标签不是主要分发手段"},
        "structure": ["导语", "小标题", "结尾引导"],
        "tone": "完整、有信息密度、书面语为主，允许长段落与论证",
        "reading_rate": 400,
        "kind": "article",
    },
    "xiaohongshu": {
        "display": "小红书",
        "aliases": ["小红书", "xhs", "red", "红书", "薯"],
        "body_chars": {"min": 150, "sweet": [300, 800], "max": 1000},
        "title_chars": {"min": 6, "sweet": [10, 20], "max": 20},
        "title_display_chars": 20,
        "summary_chars": 0,
        "tags": {"min": 3, "max": 10, "note": "话题标签是主要分发入口，建议 3–8 个"},
        "structure": ["钩子开头", "分点正文", "话题标签"],
        "tone": "第一人称、口语、短段落、可带 emoji，重体验与清单感",
        "reading_rate": 350,
        "kind": "note",
    },
    "zhihu": {
        "display": "知乎",
        "aliases": ["知乎", "zhihu", "问答"],
        "body_chars": {"min": 500, "sweet": [1000, 3000], "max": 8000},
        "title_chars": {"min": 10, "sweet": [15, 40], "max": 60},
        "title_display_chars": 40,
        "summary_chars": 0,
        "tags": {"min": 1, "max": 5, "note": "话题决定推荐池，建议 2–4 个"},
        "structure": ["结论先行", "分点论证", "总结收口"],
        "tone": "理性、有依据、可引用数据与来源，避免营销口吻",
        "reading_rate": 350,
        "kind": "answer",
    },
    "douyin": {
        "display": "抖音口播",
        "aliases": ["抖音", "douyin", "短视频", "口播", "视频号"],
        "body_chars": {"min": 100, "sweet": [180, 360], "max": 480},
        "title_chars": {"min": 6, "sweet": [10, 25], "max": 55},
        "title_display_chars": 25,
        "summary_chars": 0,
        "tags": {"min": 2, "max": 5, "note": "话题参与推荐，建议 2–4 个"},
        "structure": ["前 3 秒钩子", "主体信息", "行动引导"],
        "tone": "口语、短句、每句一个信息点，避免长定语",
        "reading_rate": 260,
        "kind": "script",
    },
    "bilibili": {
        "display": "B站",
        "aliases": ["b站", "bilibili", "哔哩哔哩", "小破站"],
        "body_chars": {"min": 50, "sweet": [80, 250], "max": 250},
        "title_chars": {"min": 6, "sweet": [12, 30], "max": 80},
        "title_display_chars": 30,
        "summary_chars": 250,
        "tags": {"min": 3, "max": 10, "note": "标签影响分区与推荐，建议 4–8 个"},
        "structure": ["简介要点", "时间轴/章节", "标签"],
        "tone": "社区化、可直接对话观众，允许玩梗",
        "reading_rate": 300,
        "kind": "video_desc",
    },
}

_ALIAS_INDEX: dict[str, str] = {}
for _key, _meta in PLATFORMS.items():
    _ALIAS_INDEX[_key] = _key
    for _a in _meta["aliases"]:
        _ALIAS_INDEX[_a.lower()] = _key


def resolve_platform(name: str) -> str:
    """把用户写的平台名（中文、英文、别名）解析成内部键。"""
    if not name:
        raise ValueError("平台名不能为空")
    key = name.strip().lower().replace(" ", "")
    if key in _ALIAS_INDEX:
        return _ALIAS_INDEX[key]
    for alias, canonical in _ALIAS_INDEX.items():
        if alias and (alias in key or key in alias):
            return canonical
    raise ValueError(f"未收录的平台：{name}。可用：{', '.join(PLATFORMS)}")


def list_platforms() -> list[dict]:
    """列出全部平台的规格摘要，供模型选择渠道。"""
    out = []
    for key, meta in PLATFORMS.items():
        out.append(
            {
                "key": key,
                "display": meta["display"],
                "kind": meta["kind"],
                "body_chars": f"{meta['body_chars']['sweet'][0]}–{meta['body_chars']['sweet'][1]}",
                "body_max": meta["body_chars"]["max"],
                "title_max": meta["title_chars"]["max"],
                "tags": f"{meta['tags']['min']}–{meta['tags']['max']}",
                "tone": meta["tone"],
            }
        )
    return out


# ---------------------------------------------------------------------------
# 计数
# ---------------------------------------------------------------------------

_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def count_units(text: str) -> dict:
    """中文按字、英文按词、数字按串计数。

    平台的字数统计口径各不相同（有的算空格，有的不算），这里给统一口径，
    目的是让改写前后可比，而不是与平台后台完全一致。
    """
    if not text:
        return {"cjk": 0, "words": 0, "numbers": 0, "total": 0, "raw_chars": 0}
    cjk = len(_CJK.findall(text))
    words = len(_WORD.findall(text))
    numbers = len(_NUMBER.findall(text))
    return {
        "cjk": cjk,
        "words": words,
        "numbers": numbers,
        "total": cjk + words + numbers,
        "raw_chars": len(text),
    }


# ---------------------------------------------------------------------------
# 体例检查
# ---------------------------------------------------------------------------

_TAG_PATTERN = re.compile(r"[#＃]([^\s#＃]{1,30})")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u2190-\u21FF\u2B00-\u2BFF]"
)
_HEADING = re.compile(r"^\s{0,3}(?:#{1,4}\s+|[一二三四五六七八九十]+[、.）)]|\d+[、.）)]\s)", re.M)
_SENTENCE_END = re.compile(r"[。！？!?…；;]")


def extract_tags(text: str) -> list[str]:
    """提取 #话题# 形式的标签，去重保序。"""
    seen: list[str] = []
    for m in _TAG_PATTERN.finditer(text or ""):
        tag = m.group(1).strip()
        if tag and tag not in seen:
            seen.append(tag)
    return seen


def _paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n|\n", text or "")]
    return [p for p in parts if p]


def _issue(level: str, field: str, message: str, **extra) -> dict:
    item = {"level": level, "field": field, "message": message}
    item.update(extra)
    return item


def check_spec(platform: str, title: str = "", body: str = "", tags: Iterable[str] | None = None) -> dict:
    """按平台规格校验标题、正文与标签，返回分项问题与总体判定。"""
    key = resolve_platform(platform)
    meta = PLATFORMS[key]
    issues: list[dict] = []

    body_stat = count_units(body)
    title_stat = count_units(title)
    body_n = body_stat["total"]
    title_n = title_stat["total"]

    # 标题
    ts = meta["title_chars"]
    if not title.strip():
        issues.append(_issue("block", "title", "标题为空", actual=0, expected=f"{ts['min']}–{ts['max']}"))
    else:
        if title_n < ts["min"]:
            issues.append(
                _issue("warn", "title", f"标题偏短（{title_n} 字），信息量不足", actual=title_n, expected=f"≥{ts['min']}")
            )
        elif title_n > ts["max"]:
            issues.append(
                _issue("block", "title", f"标题超出该平台上限（{title_n} > {ts['max']}）", actual=title_n, expected=f"≤{ts['max']}")
            )
        elif not (ts["sweet"][0] <= title_n <= ts["sweet"][1]):
            issues.append(
                _issue(
                    "info",
                    "title",
                    f"标题 {title_n} 字，不在经验区间 {ts['sweet'][0]}–{ts['sweet'][1]}",
                    actual=title_n,
                    expected=f"{ts['sweet'][0]}–{ts['sweet'][1]}",
                )
            )
        if title_n > meta["title_display_chars"]:
            issues.append(
                _issue(
                    "warn",
                    "title",
                    f"标题超过 {meta['title_display_chars']} 字后可能被折叠，关键信息须前置",
                    actual=title_n,
                    expected=f"前 {meta['title_display_chars']} 字内讲清主张",
                )
            )

    # 正文
    bs = meta["body_chars"]
    if not body.strip():
        issues.append(_issue("block", "body", "正文为空", actual=0, expected=f"{bs['min']}–{bs['max']}"))
    else:
        if body_n < bs["min"]:
            # 下限是「信息量」的经验线，不是发布门槛：一篇 120 字的小红书笔记
            # 完全可以发，只是可能讲不透。因此只报 warn，不阻断。
            issues.append(
                _issue(
                    "warn",
                    "body",
                    f"正文偏短（{body_n} 字），低于该平台经验下限 {bs['min']}，可能信息不足",
                    actual=body_n,
                    expected=f"≥{bs['min']}",
                )
            )
        elif body_n > bs["max"]:
            issues.append(
                _issue("block", "body", f"正文超出该平台上限（{body_n} > {bs['max']}）", actual=body_n, expected=f"≤{bs['max']}")
            )
        elif not (bs["sweet"][0] <= body_n <= bs["sweet"][1]):
            issues.append(
                _issue(
                    "info",
                    "body",
                    f"正文 {body_n} 字，不在经验区间 {bs['sweet'][0]}–{bs['sweet'][1]}",
                    actual=body_n,
                    expected=f"{bs['sweet'][0]}–{bs['sweet'][1]}",
                )
            )

    # 标签
    tag_list = list(tags) if tags is not None else extract_tags(body)
    tk = meta["tags"]
    if tk["min"] > 0 and len(tag_list) < tk["min"]:
        issues.append(
            _issue("warn", "tags", f"标签偏少（{len(tag_list)} 个，建议 ≥{tk['min']}）", actual=len(tag_list), expected=f"{tk['min']}–{tk['max']}")
        )
    if len(tag_list) > tk["max"]:
        issues.append(
            _issue("warn", "tags", f"标签过多（{len(tag_list)} 个，建议 ≤{tk['max']}）", actual=len(tag_list), expected=f"{tk['min']}–{tk['max']}")
        )

    # 结构要素
    paragraphs = _paragraphs(body)
    if key == "wechat":
        headings = len(_HEADING.findall(body))
        if headings < 2:
            issues.append(_issue("warn", "structure", f"小标题仅 {headings} 个，长文建议 ≥2 个分段锚点", actual=headings, expected="≥2"))
        long_paras = [i for i, p in enumerate(paragraphs) if count_units(p)["total"] > 250]
        if long_paras:
            issues.append(
                _issue("info", "structure", f"第 {', '.join(str(i + 1) for i in long_paras)} 段超过 250 字，移动端阅读负担偏重", actual=len(long_paras))
            )
    elif key == "xiaohongshu":
        if len(paragraphs) < 5:
            issues.append(_issue("warn", "structure", f"分段仅 {len(paragraphs)} 段，笔记建议 ≥5 个短段", actual=len(paragraphs), expected="≥5"))
        emoji_n = len(_EMOJI.findall(body))
        if emoji_n < 2:
            issues.append(_issue("info", "structure", f"表情符号 {emoji_n} 个，笔记通常会用来做视觉锚点", actual=emoji_n, expected="≥2"))
        if not tag_list:
            issues.append(_issue("block", "tags", "未检出话题标签，小红书主要靠标签分发", actual=0, expected=f"{tk['min']}–{tk['max']}"))
    elif key == "zhihu":
        first = paragraphs[0] if paragraphs else ""
        if count_units(first)["total"] > 200:
            issues.append(
                _issue("info", "structure", f"首段 {count_units(first)['total']} 字，知乎建议首段先给结论且在 200 字内", actual=count_units(first)["total"])
            )
        if not re.search(r"结论|总结|综上|先说|简单说", body):
            issues.append(_issue("info", "structure", "未见结论性表述，知乎读者需要明确的主张"))
    elif key == "douyin":
        sentences = [s for s in _SENTENCE_END.split(body) if s.strip()]
        if sentences:
            longest = max(count_units(s)["total"] for s in sentences)
            if longest > 40:
                issues.append(_issue("warn", "structure", f"最长单句 {longest} 字，口播长句难断句，建议 ≤40 字", actual=longest, expected="≤40"))
        hook = sentences[0] if sentences else ""
        if count_units(hook)["total"] < 8:
            issues.append(_issue("info", "structure", "开头钩子过短，前 3 秒需给出明确信息点"))

    # 汇总判定
    levels = [i["level"] for i in issues]
    if "block" in levels:
        verdict = "block"
    elif "warn" in levels:
        verdict = "needs_revision"
    elif "info" in levels:
        verdict = "pass_with_notes"
    else:
        verdict = "pass"

    return {
        "platform": key,
        "platform_display": meta["display"],
        "spec_source": SPEC_SOURCE,
        "verdict": verdict,
        "stats": {
            "title_chars": title_n,
            "body_chars": body_n,
            "body_breakdown": body_stat,
            "paragraphs": len(paragraphs),
            "tags": len(tag_list),
            "tag_list": tag_list,
        },
        "limits": {
            "title": meta["title_chars"],
            "title_display_chars": meta["title_display_chars"],
            "body": meta["body_chars"],
            "tags": meta["tags"],
        },
        "issues": issues,
        "summary": _spec_summary(meta["display"], verdict, issues, body_n, title_n),
    }


def _spec_summary(display: str, verdict: str, issues: list[dict], body_n: int, title_n: int) -> str:
    blocks = sum(1 for i in issues if i["level"] == "block")
    warns = sum(1 for i in issues if i["level"] == "warn")
    head = f"{display}：正文 {body_n} 字、标题 {title_n} 字"
    if verdict == "pass":
        return head + "，体例检查通过"
    if verdict == "pass_with_notes":
        return head + f"，通过，有 {len(issues)} 条提示"
    parts = []
    if blocks:
        parts.append(f"{blocks} 项必须修改")
    if warns:
        parts.append(f"{warns} 项建议修改")
    return head + "，" + "、".join(parts)


# ---------------------------------------------------------------------------
# 时长估算
# ---------------------------------------------------------------------------

def estimate_duration(text: str, platform: str = "douyin", mode: str = "speech") -> dict:
    """估算阅读或口播时长。

    口播按每分钟 260 字（约 4.3 字/秒），语速偏快；图文阅读按平台 ``reading_rate``。
    """
    key = resolve_platform(platform)
    meta = PLATFORMS[key]
    n = count_units(text)["total"]

    if mode == "speech":
        rate = 260
        label = "口播"
    else:
        rate = meta["reading_rate"]
        label = "阅读"

    seconds = n / rate * 60 if n else 0.0
    if mode == "speech":
        if seconds < 15:
            advice = "过短，通常不足以讲清一个完整信息点"
        elif seconds <= 60:
            advice = "适合单条短视频"
        elif seconds <= 180:
            advice = "中等时长，需要更强的结构支撑，否则完播率低"
        else:
            advice = "超过 3 分钟，建议拆条或改为中长视频"
    else:
        advice = "适合碎片阅读" if seconds <= 180 else ("需要目录或小标题支撑" if seconds <= 600 else "偏长，建议拆分")

    return {
        "platform": key,
        "platform_display": meta["display"],
        "mode": label,
        "units": n,
        "rate_per_minute": rate,
        "seconds": round(seconds, 1),
        "duration": f"{int(seconds // 60)}分{int(seconds % 60)}秒" if seconds >= 60 else f"{int(round(seconds))}秒",
        "advice": advice,
        "note": "按统一字数口径与常用语速估算，实际时长受停顿、画面、语速影响",
    }
