# -*- coding: utf-8 -*-
"""跨平台一致性核验。

只做四件有确凿证据的事，不做「语义是否一致」这类无法复核的判断：

1. **实体覆盖**：给定的品牌/产品/人名是否出现在每个平台版本里；
2. **核心信息覆盖**：核心主张的关键词在各版本中的覆盖率；
3. **数值差异**：各版本出现的数值集合差异（同一指标被改错时会暴露）；
4. **近似变体**：与给定实体编辑距离为 1 的片段，通常就是品牌名写错的地方。

设计上刻意不猜「哪个数值是对的」——工具没有事实来源，只有改写前后的对照，
所以数值差异只报「出现在哪些平台」，由人判定。
"""

from __future__ import annotations

import re

from .platforms import count_units

_NUM_UNIT = re.compile(
    r"(\d+(?:\.\d+)?)\s*(%|％|万|亿|元|块|人|家|天|周|个月|月|年|小时|分钟|秒|倍|字|条|次|件|台"
    r"|度|份|款|张|本|箱|瓶|斤|米|岁|折|公里|kg|g|ml|L)"
)
_STOP = set("的了是在和与及或就都也还很非常一个我们你们他们这个那个可以需要所以因为但是如果那么怎样如何什么为什".replace(" ", ""))
_SENT_SPLIT = re.compile(r"[。！？；;，,\n]")


def _bigrams(text: str) -> list[str]:
    """抽取中文二元片段，去掉含停用字的片段，用于粗粒度覆盖率计算。"""
    cjk = re.findall(r"[\u4e00-\u9fff]+", text or "")
    grams: list[str] = []
    for run in cjk:
        for i in range(len(run) - 1):
            g = run[i : i + 2]
            if g[0] in _STOP or g[1] in _STOP:
                continue
            if g not in grams:
                grams.append(g)
    return grams


def _find_near_variants(text: str, entity: str) -> list[str]:
    """在文本中找出与实体编辑距离为 1 的片段，通常是错别字。

    必须排除两类误报：

    1. **子串关系**：``轻氧净水`` 是 ``轻氧净水器`` 删掉一个字，编辑距离也是 1，
       但它只是同一实体的部分匹配；
    2. **跨词窗口**：正文「轻氧净水效果好」里滑出的 ``轻氧净水效`` 与实体只差末位一字，
       实际是两个词拼接，不是错别字。

    因此只接受「长度相同、且差异位于中部（非首尾）」的单字替换。

    已知局限：实体首字或末字被写错（如 ``轻氧净水汽``）不会被检出。这是刻意取舍——
    首尾单字差异与滑动窗口边界无法区分，误报会让使用者整体不信任该工具，
    而品牌名漂移（氧→养这类同音替换）绝大多数发生在中部。
    """
    if not entity or len(entity) < 2:
        return []
    found: list[str] = []
    n = len(entity)
    for i in range(0, len(text) - n + 1):
        frag = text[i : i + n]
        if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9\-]+", frag):
            continue
        if frag == entity:
            continue
        diff = [k for k, (a, b) in enumerate(zip(frag, entity)) if a != b]
        if len(diff) != 1:
            continue
        pos = diff[0]
        # 差异必须在实体内部，首尾位置无法与窗口边界区分，一律不报
        if pos == 0 or pos == n - 1:
            continue
        if frag not in found:
            found.append(frag)
    return found[:5]


def _numbers(text: str) -> dict[str, list[str]]:
    """抽取「数字+单位」，按单位归组，用于跨平台对照。"""
    out: dict[str, list[str]] = {}
    for m in _NUM_UNIT.finditer(text or ""):
        unit = m.group(2).replace("％", "%")
        token = f"{m.group(1)}{unit}"
        out.setdefault(unit, [])
        if token not in out[unit]:
            out[unit].append(token)
    return out


def check_consistency(
    variants: dict,
    entities: list[str] | None = None,
    key_message: str = "",
    cta: str = "",
    coverage_threshold: float = 0.6,
) -> dict:
    """核验多平台版本之间的一致性。

    Args:
        variants: ``{"wechat": {"title": "...", "body": "..."}, "xiaohongshu": {...}}``
        entities: 必须保持一致的专有名词，如品牌名、产品名、人名。
        key_message: 核心主张，用于计算各版本的关键词覆盖率。
        cta: 期望的行动引导；给了就检查各版本是否都有。
        coverage_threshold: 核心信息覆盖率下限，低于则判为不一致。
    """
    if not variants:
        raise ValueError("variants 不能为空，至少提供一个平台版本")

    entities = [e.strip() for e in (entities or []) if e and e.strip()]
    names = list(variants.keys())
    texts: dict[str, str] = {}
    for name, payload in variants.items():
        if isinstance(payload, dict):
            texts[name] = f"{payload.get('title', '')}\n{payload.get('body', '')}"
        else:
            texts[name] = str(payload)

    issues: list[dict] = []

    # 1. 实体覆盖
    entity_matrix: dict[str, dict[str, bool]] = {}
    for ent in entities:
        row = {name: (ent in texts[name]) for name in names}
        entity_matrix[ent] = row
        missing_in = [n for n, ok in row.items() if not ok]
        if missing_in:
            issues.append(
                {
                    "level": "warn",
                    "category": "实体缺失",
                    "message": f"「{ent}」未出现在：{'、'.join(missing_in)}",
                    "detail": missing_in,
                }
            )
        for name in names:
            near = _find_near_variants(texts[name], ent)
            if near:
                issues.append(
                    {
                        "level": "warn",
                        "category": "疑似错别字",
                        "message": f"{name} 中出现「{'、'.join(near)}」，与「{ent}」仅差一个字，疑似写错",
                        "detail": near,
                    }
                )

    # 2. 核心信息覆盖
    coverage: dict[str, float] = {}
    missing_grams: dict[str, list[str]] = {}
    if key_message.strip():
        grams = _bigrams(key_message)
        for name in names:
            if not grams:
                coverage[name] = 1.0
                continue
            hit = [g for g in grams if g in texts[name]]
            coverage[name] = round(len(hit) / len(grams), 2)
            miss = [g for g in grams if g not in texts[name]]
            missing_grams[name] = miss[:8]
            if coverage[name] < coverage_threshold:
                issues.append(
                    {
                        "level": "warn",
                        "category": "核心信息缺失",
                        "message": f"{name} 对核心主张的覆盖率 {int(coverage[name] * 100)}%，低于 {int(coverage_threshold * 100)}%",
                        "detail": {"coverage": coverage[name], "missing_fragments": miss[:6]},
                    }
                )

    # 3. 数值差异
    num_by_platform = {name: _numbers(texts[name]) for name in names}
    units = sorted({u for d in num_by_platform.values() for u in d})
    numeric_diff: list[dict] = []
    for unit in units:
        sets = {name: set(num_by_platform[name].get(unit, [])) for name in names}
        all_tokens = sorted({t for s in sets.values() for t in s})
        if len(all_tokens) > 1:
            where = {t: [n for n in names if t in sets[n]] for t in all_tokens}
            only_some = {t: w for t, w in where.items() if len(w) < len(names)}
            if only_some and len(names) > 1:
                numeric_diff.append({"unit": unit, "tokens": only_some})
    if numeric_diff:
        issues.append(
            {
                "level": "info",
                "category": "数值仅部分平台出现",
                "message": f"{len(numeric_diff)} 组数值未在所有平台出现，多为各平台取舍不同；若为同一指标则需核对",
                "detail": numeric_diff[:6],
            }
        )

    # 4. CTA 检查
    cta_presence: dict[str, bool] = {}
    if cta.strip():
        for name in names:
            cta_presence[name] = cta in texts[name]
        absent = [n for n, ok in cta_presence.items() if not ok]
        if absent:
            issues.append(
                {
                    "level": "warn",
                    "category": "行动引导缺失",
                    "message": f"未包含行动引导「{cta}」的平台：{'、'.join(absent)}",
                    "detail": absent,
                }
            )

    # 5. 字数与失衡
    stats = {name: count_units(texts[name])["total"] for name in names}
    if len(names) > 1:
        ordered = sorted(stats.items(), key=lambda x: -x[1])
        if ordered[0][1] > 0 and ordered[-1][1] / ordered[0][1] < 0.15:
            issues.append(
                {
                    "level": "info",
                    "category": "篇幅失衡",
                    "message": f"{ordered[-1][0]} 仅 {ordered[-1][1]} 字，为 {ordered[0][0]} 的 {int(ordered[-1][1] / ordered[0][1] * 100)}%，可能未完成改写",
                    "detail": stats,
                }
            )

    levels = [i["level"] for i in issues]
    if "block" in levels:
        verdict = "inconsistent"
    elif "warn" in levels:
        verdict = "needs_fix"
    elif "info" in levels:
        verdict = "pass_with_notes"
    else:
        verdict = "consistent"

    return {
        "verdict": verdict,
        "platforms": names,
        "coverage": coverage,
        "entity_matrix": entity_matrix,
        "stats": stats,
        "issues": issues,
        "summary": _consistency_summary(verdict, issues, names),
        "note": "只核对改写前后的可对照项；数值差异不判断对错，事实以原始稿件为准",
    }


def _consistency_summary(verdict: str, issues: list[dict], names: list[str]) -> str:
    if verdict == "consistent":
        return f"{len(names)} 个平台版本一致，未发现缺失或冲突"
    warns = [i for i in issues if i["level"] == "warn"]
    infos = [i for i in issues if i["level"] == "info"]
    parts = []
    if warns:
        cats = "、".join(sorted({i["category"] for i in warns}))
        parts.append(f"{len(warns)} 项需修正（{cats}）")
    if infos:
        parts.append(f"{len(infos)} 项提示")
    return "；".join(parts)
