# -*- coding: utf-8 -*-
"""标题评分与选题简报校验。

评分设计
--------
不评价「文采」，只评价**可复核的结构特征**：长度是否在平台区间内、有没有具体信息
（数字、时间、对象）、有没有结构力（疑问/对比/清单）、有没有价值承诺、有没有空泛词。
每一项都给出来源证据（命中的词或缺失的项），使用者可以不同意总分，但能看到分是怎么来的。

分数区间含义：
- 80–100  结构完整，可直接用
- 60–79   有短板，按 ``suggestions`` 改一到两处即可
- 40–59   信息不足或空泛，建议重写
- 0–39    基本不可用
"""

from __future__ import annotations

import re

from .platforms import PLATFORMS, count_units, resolve_platform

# 价值词：出现即说明标题对读者有明确承诺
_VALUE_WORDS = [
    "怎么", "如何", "为什么", "方法", "步骤", "清单", "攻略", "模板", "避坑", "误区",
    "对比", "区别", "指南", "技巧", "案例", "拆解", "复盘", "入门", "进阶", "实测",
    "省钱", "提效", "效率", "增长", "转化", "变现", "选型", "替代", "自测",
]

# 空泛词：出现即说明标题没有具体信息
_VAGUE_WORDS = [
    "关于", "浅谈", "浅析", "一些", "某些", "随便", "聊聊", "说说", "杂谈", "随想",
    "有感", "初探", "略谈", "小记", "碎碎念", "日常",
]

# 结构力标记
_QUESTION = re.compile(r"[？?]|为什么|如何|怎么|是不是|要不要|能不能|该不该")
_COMPARE = re.compile(r"vs|VS|对比|区别|还是|不如|取代|替代")
_LISTICLE = re.compile(r"\d+\s*(?:个|条|种|步|招|款|大)|清单|盘点|合集")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TIME = re.compile(r"\d+\s*(?:天|周|月|年|小时|分钟|秒)|今天|本周|今年|去年|最近")
_COLON = re.compile(r"[：:]")
_STRONG = re.compile(r"[！!]")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def score_title(title: str, platform: str = "wechat", keyword: str = "") -> dict:
    """按平台给标题打分，返回分项证据与改法。

    Args:
        title: 待评标题。
        platform: 目标平台，用于长度区间与展示字数判断。
        keyword: 核心关键词（如产品名、主题词），用于判断是否前置。
    """
    key = resolve_platform(platform)
    meta = PLATFORMS[key]
    ts = meta["title_chars"]
    n = count_units(title)["total"]

    # 空标题直接判 0，不再逐项赋分——否则「具体不空泛」与「关键词中性」两项
    # 会给空字符串白送 20 分，使用者会误以为「随便写个标题也有 20 分保底」。
    if not title.strip():
        return {
            "title": title,
            "platform": key,
            "platform_display": meta["display"],
            "score": 0.0,
            "band": "基本不可用",
            "chars": 0,
            "dimensions": [],
            "weakest": [],
            "suggestions": ["先写出一个完整标题，再迭代：对象 + 结果 + 结构钩子"],
            "summary": "0 分（标题为空）",
            "note": "评分只衡量可复核的结构特征，不代表内容质量",
        }

    dims: list[dict] = []
    suggestions: list[str] = []

    # 1. 长度（20）
    if n > ts["max"]:
        length_score = 0.0
        length_ev = f"{n} 字，超出上限 {ts['max']}"
        suggestions.append(f"压到 {ts['sweet'][1]} 字以内，删去修饰语而非信息点")
    elif ts["sweet"][0] <= n <= ts["sweet"][1]:
        length_score = 20.0
        length_ev = f"{n} 字，在经验区间 {ts['sweet'][0]}–{ts['sweet'][1]}"
    else:
        # 偏离区间但不违规，按距离线性扣分
        if n < ts["sweet"][0]:
            gap = ts["sweet"][0] - n
            length_score = _clamp(20 - gap * 2, 6, 20)
            length_ev = f"{n} 字，短于经验区间下限 {ts['sweet'][0]}"
            suggestions.append(f"补一个具体信息（对象/数字/结果），加到 {ts['sweet'][0]} 字以上")
        else:
            gap = n - ts["sweet"][1]
            length_score = _clamp(20 - gap * 1.5, 6, 20)
            length_ev = f"{n} 字，长于经验区间上限 {ts['sweet'][1]}"
            suggestions.append(f"删到 {ts['sweet'][1]} 字以内，长标题在移动端会被折叠")
    dims.append({"name": "长度合规", "score": round(length_score, 1), "max": 20, "evidence": length_ev})

    # 2. 信息具体度（20）：数字、时间、专名、明确对象、核心词
    specific_hits = []
    if _NUMBER.search(title):
        specific_hits.append("含数字")
    if _TIME.search(title):
        specific_hits.append("含时间")
    if re.search(r"[A-Za-z]{2,}", title):
        specific_hits.append("含专有名词")
    if re.search(r"[\u4e00-\u9fff]{2,}(?:行业|岗位|人群|品类|城市|品牌|笔记|账号|投放|转化|打开率)", title):
        specific_hits.append("含明确对象")
    # 核心词出现即说明读者能判断「说的是不是我关心的东西」，计入具体度。
    # 否则「为什么你的小红书笔记没人看？」这类合格标题会因缺数字被压到 60 分。
    if keyword and keyword in title and "含明确对象" not in specific_hits:
        specific_hits.append("含核心词")
    spec_score = min(20.0, len(specific_hits) * 7.0)
    spec_ev = "、".join(specific_hits) if specific_hits else "无数字、时间或明确对象，读者无法判断与自己是否相关"
    if len(specific_hits) < 2:
        missing_kind = "时间范围或明确对象" if "含数字" in specific_hits else "数字、时间范围或明确对象"
        suggestions.append(f"再补一个具体锚点：{missing_kind}")
    dims.append({"name": "信息具体度", "score": spec_score, "max": 20, "evidence": spec_ev})

    # 3. 结构力（20）
    struct_hits = []
    if _QUESTION.search(title):
        struct_hits.append("疑问/设问")
    if _COMPARE.search(title):
        struct_hits.append("对比")
    if _LISTICLE.search(title):
        struct_hits.append("清单/数量")
    if _COLON.search(title):
        struct_hits.append("冒号分栏")
    struct_score = min(20.0, len(struct_hits) * 8.0)
    struct_ev = "、".join(struct_hits) if struct_hits else "平铺陈述，缺少疑问/对比/清单等结构钩子"
    if not struct_hits:
        suggestions.append("换成有结构的形式：疑问句、对比结构或「N 个方法」清单式")
    dims.append({"name": "结构力", "score": struct_score, "max": 20, "evidence": struct_ev})

    # 4. 价值承诺（15）
    value_hits = [w for w in _VALUE_WORDS if w in title]
    value_score = min(15.0, len(value_hits) * 7.5)
    value_ev = "、".join(value_hits[:4]) if value_hits else "未体现读者能得到什么"
    if not value_hits:
        suggestions.append("补上读者收益词：怎么/方法/清单/避坑/实测")
    dims.append({"name": "价值承诺", "score": value_score, "max": 15, "evidence": value_ev})

    # 5. 无空泛（15）：空泛词、极端修饰
    vague_hits = [w for w in _VAGUE_WORDS if w in title]
    extreme = re.findall(r"最(?![后近终初少低多小早新佳先])|第一(?![步次天周月章节个条种批轮期部分])", title)
    noise = vague_hits + extreme
    clean_score = _clamp(15 - len(noise) * 6, 0, 15)
    clean_ev = "、".join(noise) if noise else "无空泛词与绝对化用语"
    if vague_hits:
        suggestions.append(f"删去空泛词：{'、'.join(vague_hits)}")
    if extreme:
        suggestions.append(f"删去绝对化用语：{'、'.join(extreme)}（且违反《广告法》第九条）")
    dims.append({"name": "具体不空泛", "score": clean_score, "max": 15, "evidence": clean_ev})

    # 6. 关键词前置（10）
    if keyword:
        head = title[:10]
        if keyword in head:
            kw_score = 10.0
            kw_ev = f"关键词「{keyword}」出现在前 10 字"
        elif keyword in title:
            kw_score = 4.0
            kw_ev = f"关键词「{keyword}」在标题中但未前置"
            suggestions.append(f"把「{keyword}」提到标题前 8 字，移动端折叠后仍可见")
        else:
            kw_score = 0.0
            kw_ev = f"未包含关键词「{keyword}」"
            suggestions.append(f"标题需包含核心词「{keyword}」，否则检索与推荐匹配度低")
    else:
        kw_score = 5.0
        kw_ev = "未提供关键词，按中性计分"
    dims.append({"name": "关键词前置", "score": kw_score, "max": 10, "evidence": kw_ev})

    total = round(sum(d["score"] for d in dims), 1)
    if total >= 80:
        band = "可直接用"
    elif total >= 60:
        band = "有短板，改一到两处即可"
    elif total >= 40:
        band = "信息不足或空泛，建议重写"
    else:
        band = "基本不可用"

    weakest = sorted(dims, key=lambda d: d["score"] / d["max"])[:2]

    return {
        "title": title,
        "platform": key,
        "platform_display": meta["display"],
        "score": total,
        "band": band,
        "chars": n,
        "dimensions": dims,
        "weakest": [{"name": d["name"], "score": d["score"], "max": d["max"], "evidence": d["evidence"]} for d in weakest],
        "suggestions": suggestions[:5],
        "summary": f"{total} 分（{band}）。最短板：{weakest[0]['name']}（{weakest[0]['score']}/{weakest[0]['max']}）、{weakest[1]['name']}（{weakest[1]['score']}/{weakest[1]['max']}）",
        "note": "评分只衡量可复核的结构特征，不代表内容质量；80 分以上仍需人工判断是否与正文一致",
    }


# ---------------------------------------------------------------------------
# 选题简报
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = {
    "target_audience": ("目标人群", "谁在看：具体到身份 + 处境，如「刚接手投放的 0–2 年运营」"),
    "core_message": ("核心主张", "一句话说清读者要记住什么，须可判断真假"),
    "supporting_points": ("支撑点", "2–4 条依据：数据、案例、原理、对比"),
    "cta": ("行动引导", "读完做什么：收藏、评论、试用、自查"),
    "differentiator": ("差异点", "与同类内容的区别：独家数据、亲身经历、反向观点"),
}

_EMPTY_PHRASES = ["不知道", "随便", "看情况", "待定", "暂无", "无", "-", "todo", "TBD"]


def check_brief(brief: dict) -> dict:
    """校验选题简报是否具备下笔条件。

    简报任一必填项缺失或明显空洞时，不应进入改写环节——否则改写器会自行补全
    事实，产生编造。这是本工具在流程上最关键的一道前置门禁。
    """
    missing: list[dict] = []
    weak: list[dict] = []
    present: list[str] = []

    for field, (label, hint) in _REQUIRED_FIELDS.items():
        raw = brief.get(field)
        if isinstance(raw, (list, tuple)):
            value = "；".join(str(x) for x in raw if str(x).strip())
        else:
            value = str(raw or "").strip()

        if not value or value.lower() in [p.lower() for p in _EMPTY_PHRASES]:
            missing.append({"field": field, "label": label, "hint": hint})
            continue

        units = count_units(value)["total"]
        if units < 6:
            weak.append({"field": field, "label": label, "value": value, "hint": f"过短（{units} 字），{hint}"})
            continue
        present.append(field)

    if brief.get("supporting_points"):
        sp = brief["supporting_points"]
        sp_list = sp if isinstance(sp, (list, tuple)) else [s for s in re.split(r"[；;\n]", str(sp)) if s.strip()]
        if len(sp_list) < 2:
            weak.append({"field": "supporting_points", "label": "支撑点", "value": str(sp), "hint": "少于 2 条，单点支撑难以说服"})

    coverage = len(present) / len(_REQUIRED_FIELDS)
    if missing:
        verdict = "blocked"
    elif weak:
        verdict = "needs_completion"
    else:
        verdict = "ready"

    return {
        "verdict": verdict,
        "coverage": round(coverage, 2),
        "present": present,
        "missing": missing,
        "weak": weak,
        "summary": _brief_summary(verdict, missing, weak, coverage),
        "note": "简报未齐时不应进入改写；改写器不得自行补全未提供的数据、案例与引用",
    }


def _brief_summary(verdict: str, missing: list, weak: list, coverage: float) -> str:
    if verdict == "ready":
        return f"简报完整（覆盖率 {int(coverage * 100)}%），可进入改写"
    if verdict == "blocked":
        names = "、".join(m["label"] for m in missing)
        return f"缺少必填项：{names}，暂不可进入改写"
    names = "、".join(w["label"] for w in weak)
    return f"必填项齐全但偏薄：{names}，建议补充后再改写"
