# -*- coding: utf-8 -*-
"""合规检测：绝对化用语、虚假承诺与平台导流风险。

设计取舍
--------
1. **宁可漏报，不可误报**。误报会让模型把正常文案判成违规，使用者很快就不再信任
   这个工具。因此对「最」「第一」「100%」这类高频字词都配了豁免规则，
   只有确定是最高级/保证性用法时才报。
2. 每条命中都给出 ``context``（前后文）与 ``suggestion``（改法），
   模型可以据此给出可执行的修改，而不是只说「涉嫌违规」。
3. 法条编号指向现行《中华人民共和国广告法》，但**具体适用需法务确认**——
   同一句话在不同品类、不同发布主体下结论可能不同，工具只做筛查提示。
"""

from __future__ import annotations

import re

LAW_NOTE = "法条编号依现行《中华人民共和国广告法》，具体适用需法务确认；本检查为筛查提示，不构成法律意见"


# ---------------------------------------------------------------------------
# 规则库
# ---------------------------------------------------------------------------

_RULES: list[dict] = [
    {
        "category": "绝对化用语",
        "level": "block",
        "law": "《广告法》第九条",
        "reason": "不得使用「国家级」「最高级」「最佳」等表示最高程度的用语",
        "words": [
            "国家级", "最高级", "最佳", "最好", "最强", "最优", "最先进", "最专业", "最权威",
            "第一品牌", "全国第一", "全球第一", "行业第一", "销量第一", "排名第一", "口碑第一",
            "顶级", "顶尖", "极致", "极品", "唯一", "独家", "首创", "史无前例", "前所未有",
            "万能", "永久", "绝对", "百分百", "100%", "全网最低", "史上最低", "无人能及", "无可替代",
        ],
    },
    {
        "category": "虚假承诺",
        "level": "block",
        "law": "《广告法》第二十八条",
        "reason": "以虚假或引人误解的内容欺骗、误导消费者",
        "words": [
            "包治百病", "药到病除", "立竿见影", "一次见效", "永不复发", "彻底根治",
            "稳赚不赔", "保本保收益", "零风险", "无风险高收益", "包过", "保过", "必过",
            "无效退款", "假一赔十", "永久有效", "终身免费", "躺着赚钱", "日入过万",
        ],
    },
    {
        "category": "医疗功效宣称",
        "level": "warn",
        "law": "《广告法》第十七条",
        "reason": "非医疗、药品、医疗器械广告不得涉及疾病治疗功能",
        "words": [
            "治疗", "治愈", "根治", "疗效", "抗癌", "消炎", "降血压", "降血糖", "降血脂",
            "排毒", "祛斑", "生发", "丰胸", "壮阳", "增强免疫力", "修复细胞", "替代药物",
            "见效", "疗程", "药效", "无副作用", "纯天然无害",
        ],
    },
    {
        "category": "金融收益承诺",
        "level": "warn",
        "law": "《广告法》第二十五条",
        "reason": "投资回报预期类广告不得对未来收益作保证性承诺，须提示风险",
        "words": [
            "保本", "保收益", "年化收益", "稳赚", "高回报", "翻倍", "暴富", "财富自由",
            "无风险套利", "刚性兑付",
        ],
    },
    {
        "category": "教育培训承诺",
        "level": "warn",
        "law": "《广告法》第二十四条",
        "reason": "教育、培训广告不得对升学、通过考试、获得证书或培训效果作保证性承诺",
        "words": [
            "保offer", "包就业", "保分", "提分保证", "包拿证", "一次通过", "七天速成",
            "三天学会", "零基础速成", "名师一对一保过",
        ],
    },
    {
        "category": "平台外导流",
        "level": "info",
        "law": "各平台社区规范",
        "reason": "多数平台限制站外导流，具体尺度随平台与账号状态变化",
        "words": [
            "加微信", "加V", "私信我", "私信领", "扫码", "二维码", "点击链接", "站外购买",
            "淘宝搜", "拼多多搜", "公众号回复", "进群领",
        ],
    },
    {
        "category": "低质诱导",
        "level": "info",
        "law": "各平台社区规范",
        "reason": "诱导互动、标题党可能被限流",
        "words": [
            "不转不是中国人", "点赞过万", "转发抽奖", "关注才能看", "惊呆", "震惊",
            "速看马上删", "99%的人不知道", "看完删",
        ],
    },
]

# 单字/短语规则：需要上下文判断，单独处理
_PATTERN_RULES: list[dict] = [
    {
        "category": "绝对化用语",
        "level": "block",
        "law": "《广告法》第九条",
        "reason": "「最」字用于最高级表述",
        "pattern": re.compile(r"最(?![后近终初少低多小早新佳先])"),
        "suggestion": "去掉最高级，改为可验证的具体描述（如「连续 3 年销量领先」并附来源）",
    },
    {
        "category": "绝对化用语",
        "level": "block",
        "law": "《广告法》第九条",
        "reason": "「第一」用于排名表述",
        "pattern": re.compile(r"第[一1](?![步次天周月章节页个条种批轮期部分])"),
        "suggestion": "改为具体排名与时间范围，并注明数据来源",
    },
    {
        "category": "绝对化用语",
        "level": "warn",
        "law": "《广告法》第十一条",
        "reason": "使用数据、统计资料等引用内容应当真实、准确并表明出处",
        "pattern": re.compile(r"\d+(?:\.\d+)?\s*(?:万|亿)?\s*(?:用户|人|家|企业|品牌)\s*(?:都在用|的选择|共同选择)"),
        "suggestion": "补充数据口径与来源，或改为定性表述",
    },
]

# 豁免：出现在这些词中的「最/第一」不是最高级用法
_EXEMPT_CONTEXT = re.compile(
    r"(最后|最近|最终|最初|最少|最多|最低|最高限|最早|最新|最佳实践|第一步|第一次|第一天|第一周|第一章|第一节|第一部分)"
)

_SUGGESTIONS = {
    "绝对化用语": "改为可验证的具体事实（时间范围 + 数据 + 来源），或直接删去程度修饰",
    "虚假承诺": "删除保证性表述，改为适用条件与可能结果，并加风险提示",
    "医疗功效宣称": "删除功效表述；如为药品/器械广告须提供批准文号并按广告审查内容发布",
    "金融收益承诺": "删除收益承诺，补充「投资有风险」等风险提示，展示历史业绩需注明不代表未来",
    "教育培训承诺": "删除通过率/就业/提分保证，改为课程内容与适用人群描述",
    "平台外导流": "改为平台内可用的承接方式（主页、橱窗、合集），或按平台规则申请白名单",
    "低质诱导": "改为与内容价值相关的自然引导",
}


# ---------------------------------------------------------------------------
# 检测
# ---------------------------------------------------------------------------

def _context(text: str, start: int, end: int, width: int = 14) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    snippet = text[left:right].replace("\n", " ")
    return ("…" if left > 0 else "") + snippet + ("…" if right < len(text) else "")


def check_compliance(text: str, strict: bool = False) -> dict:
    """扫描文本中的合规风险，按等级分类返回。

    Args:
        text: 待检文本（标题与正文可合并传入）。
        strict: 为 True 时把 ``info`` 级也计为需处理，用于发布前的强校验。
    """
    if not text or not text.strip():
        return {
            "verdict": "empty",
            "hits": [],
            "counts": {"block": 0, "warn": 0, "info": 0},
            "law_note": LAW_NOTE,
            "summary": "文本为空，未执行检查",
        }

    candidates: list[dict] = []

    for rule in _RULES:
        for word in rule["words"]:
            for m in re.finditer(re.escape(word), text):
                if word in ("最", "第一") and _EXEMPT_CONTEXT.search(text, max(0, m.start() - 2), m.end() + 3):
                    continue
                candidates.append(
                    {
                        "word": word,
                        "category": rule["category"],
                        "level": rule["level"],
                        "law": rule["law"],
                        "reason": rule["reason"],
                        "position": m.start(),
                        "end": m.end(),
                        "context": _context(text, m.start(), m.end()),
                        "suggestion": _SUGGESTIONS.get(rule["category"], "按平台规范调整表述"),
                    }
                )

    for rule in _PATTERN_RULES:
        for m in rule["pattern"].finditer(text):
            frag = m.group(0)
            if _EXEMPT_CONTEXT.search(text, max(0, m.start() - 2), m.end() + 3):
                continue
            candidates.append(
                {
                    "word": frag,
                    "category": rule["category"],
                    "level": rule["level"],
                    "law": rule["law"],
                    "reason": rule["reason"],
                    "position": m.start(),
                    "end": m.end(),
                    "context": _context(text, m.start(), m.end()),
                    "suggestion": rule["suggestion"],
                }
            )

    # 区间去重：同一处命中若被更长的命中完整覆盖，只保留最长的那个。
    # 否则「行业第一品牌」会同时报出「行业第一」「第一品牌」「第一」三条，
    # 使用者无法判断要改几处。
    candidates.sort(key=lambda c: (c["position"], -(c["end"] - c["position"])))
    hits: list[dict] = []
    occupied: list[tuple[int, int]] = []
    for cand in candidates:
        span = (cand["position"], cand["end"])
        if any(span[0] < e and s < span[1] for s, e in occupied):
            continue
        occupied.append(span)
        cand.pop("end", None)
        hits.append(cand)

    hits.sort(key=lambda h: ({"block": 0, "warn": 1, "info": 2}[h["level"]], h["position"]))
    counts = {
        "block": sum(1 for h in hits if h["level"] == "block"),
        "warn": sum(1 for h in hits if h["level"] == "warn"),
        "info": sum(1 for h in hits if h["level"] == "info"),
    }

    if counts["block"]:
        verdict = "block"
    elif counts["warn"] or (strict and counts["info"]):
        verdict = "needs_revision"
    elif counts["info"]:
        verdict = "pass_with_notes"
    else:
        verdict = "pass"

    by_cat: dict[str, int] = {}
    for h in hits:
        by_cat[h["category"]] = by_cat.get(h["category"], 0) + 1

    return {
        "verdict": verdict,
        "counts": counts,
        "categories": by_cat,
        "hits": hits[:40],
        "truncated": len(hits) > 40,
        "law_note": LAW_NOTE,
        "summary": _summary(verdict, counts, by_cat),
    }


def _summary(verdict: str, counts: dict, by_cat: dict) -> str:
    if verdict == "pass":
        return "未检出合规风险词"
    parts = []
    if counts["block"]:
        parts.append(f"{counts['block']} 处必须修改")
    if counts["warn"]:
        parts.append(f"{counts['warn']} 处需提供依据或改述")
    if counts["info"]:
        parts.append(f"{counts['info']} 处提示")
    cats = "、".join(f"{k}{v}处" for k, v in sorted(by_cat.items(), key=lambda x: -x[1]))
    return "；".join(parts) + f"（{cats}）"


def rewrite_safety_list(hits: list[dict], limit: int = 8) -> list[str]:
    """把命中整理成可直接执行的修改清单（去重，按等级排序）。"""
    out: list[str] = []
    seen: set[str] = set()
    for h in hits:
        key = f"{h['word']}|{h['category']}"
        if key in seen:
            continue
        seen.add(key)
        out.append(f"[{h['level']}] 「{h['word']}」→ {h['suggestion']}（{h['law']}）")
        if len(out) >= limit:
            break
    return out
