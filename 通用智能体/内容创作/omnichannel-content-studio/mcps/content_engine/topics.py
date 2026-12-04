# -*- coding: utf-8 -*-
"""方法论条目索引。

``code`` 与 ``knowledge/`` 下的讲义标题一一对应，``locate_playbook`` 返回的编号
可直接在讲义里命中。改动条目时必须同步改讲义，否则模型会引用到不存在的编号——
这是知识库类智能体最常见的漂移问题，单测里有对应的一致性检查。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

CHAPTERS: list[dict] = [
    {"code": "01", "title": "平台调性与规格", "file": "01-平台调性与规格.md"},
    {"code": "02", "title": "选题与角度", "file": "02-选题与角度.md"},
    {"code": "03", "title": "标题与开头", "file": "03-标题与开头.md"},
    {"code": "04", "title": "结构与节奏", "file": "04-结构与节奏.md"},
    {"code": "05", "title": "一稿多改矩阵", "file": "05-一稿多改矩阵.md"},
    {"code": "06", "title": "合规红线", "file": "06-合规红线.md"},
    {"code": "07", "title": "一致性与交付检查", "file": "07-一致性与交付检查.md"},
]

TOPICS: list[dict] = [
    # 01 平台调性与规格
    {
        "code": "CD-01-01",
        "title": "五个渠道的定位差异",
        "chapter": "01",
        "file": "01-平台调性与规格.md",
        "keywords": ["平台", "渠道", "定位", "选择平台", "发哪里", "分发"],
        "summary": "同一内容在不同渠道承担的职能不同：公众号做沉淀，小红书做发现，知乎做信任，抖音做触达，B站做深度。先定渠道再定写法。",
    },
    {
        "code": "CD-01-02",
        "title": "各渠道规格与体例对照",
        "chapter": "01",
        "file": "01-平台调性与规格.md",
        "keywords": ["规格", "字数", "标题长度", "标签", "上限", "体例"],
        "summary": "标题、正文字数、标签数量、结构要素的经验区间；数值为社区通行经验值，非平台硬限制。",
    },
    {
        "code": "CD-01-03",
        "title": "渠道规则会变，不要写死经验值",
        "chapter": "01",
        "file": "01-平台调性与规格.md",
        "keywords": ["规则变化", "写死", "过期", "复核", "平台更新"],
        "summary": "经验值只作起点。发布前应回到平台后台确认当前上限，工具返回值须标注来源与时效。",
    },
    {
        "code": "CD-01-04",
        "title": "如何为一个内容选主渠道",
        "chapter": "01",
        "file": "01-平台调性与规格.md",
        "keywords": ["主渠道", "渠道选择", "优先级", "首发", "sequencing"],
        "summary": "按目标（拉新/转化/沉淀）、受众在哪个平台活跃、内容形态（图文/视频）三要素选主渠道，其余渠道做适配而非复制。",
    },
    {
        "code": "CD-01-05",
        "title": "账号阶段与渠道策略",
        "chapter": "01",
        "file": "01-平台调性与规格.md",
        "keywords": ["冷启动", "账号阶段", "起号", "粉丝量", "策略"],
        "summary": "冷启动期单渠道打透优于全渠道铺开；有存量后再做矩阵分发，否则每个渠道都做不深。",
    },
    # 02 选题与角度
    {
        "code": "CD-02-01",
        "title": "选题简报的五个必填项",
        "chapter": "02",
        "file": "02-选题与角度.md",
        "keywords": ["选题", "简报", "brief", "目标人群", "核心信息", "支撑点"],
        "summary": "目标人群、核心主张、支撑点、行动引导、差异点。缺任一项就改写，改写器会自行补事实。",
    },
    {
        "code": "CD-02-02",
        "title": "目标人群要写到「处境」",
        "chapter": "02",
        "file": "02-选题与角度.md",
        "keywords": ["目标人群", "受众", "画像", "用户", "处境"],
        "summary": "「运营从业者」不是人群，「刚接手投放、KPI 背在身上的 0–2 年运营」才是。人群描述越具体，语言与案例越可对上。",
    },
    {
        "code": "CD-02-03",
        "title": "从痛点到选题的四种切法",
        "chapter": "02",
        "file": "02-选题与角度.md",
        "keywords": ["选题角度", "切入点", "痛点", "反常识", "场景"],
        "summary": "场景化（什么时候会遇到）、反常识（多数人做错了什么）、对比（A 与 B 的差别）、拆解（一个案例怎么成的）。",
    },
    {
        "code": "CD-02-04",
        "title": "选题的可行性自检",
        "chapter": "02",
        "file": "02-选题与角度.md",
        "keywords": ["可行性", "自检", "能不能写", "素材", "证据"],
        "summary": "手上有几个可验证的支撑点？没有一手数据或案例时，选题应降级为「方法梳理」而不是「实测结论」。",
    },
    {
        "code": "CD-02-05",
        "title": "差异点从哪来",
        "chapter": "02",
        "file": "02-选题与角度.md",
        "keywords": ["差异点", "同质化", "独特", "不一样"],
        "summary": "独家数据、亲历细节、反向观点、更细的颗粒度、更早的时间点。五者至少占一个，否则是复述。",
    },
    # 03 标题与开头
    {
        "code": "CD-03-01",
        "title": "标题的六个可复核维度",
        "chapter": "03",
        "file": "03-标题与开头.md",
        "keywords": ["标题", "评分", "维度", "标题公式"],
        "summary": "长度、信息具体度、结构力、价值承诺、不空泛、关键词前置。前 10 字决定折叠后是否可见。",
    },
    {
        "code": "CD-03-02",
        "title": "五种高命中标题结构",
        "chapter": "03",
        "file": "03-标题与开头.md",
        "keywords": ["标题结构", "疑问句", "清单式", "对比式", "数字"],
        "summary": "疑问式、清单式（N 个方法）、对比式（A vs B）、结果前置式、时间锚定式。结构决定可读性，不是修辞。",
    },
    {
        "code": "CD-03-03",
        "title": "开头三句的写法",
        "chapter": "03",
        "file": "03-标题与开头.md",
        "keywords": ["开头", "钩子", "前三秒", "导语", "首段"],
        "summary": "第一句给处境，第二句给冲突或代价，第三句给承诺。公众号可铺陈两段，短视频只有 3 秒。",
    },
    {
        "code": "CD-03-04",
        "title": "标题党的边界",
        "chapter": "03",
        "file": "03-标题与开头.md",
        "keywords": ["标题党", "夸张", "边界", "落差"],
        "summary": "标题承诺必须在正文前 1/3 兑现；兑现不了的悬念属于误导，也是平台限流高发点。",
    },
    {
        "code": "CD-03-05",
        "title": "同一内容的多标题策略",
        "chapter": "03",
        "file": "03-标题与开头.md",
        "keywords": ["多标题", "A/B", "测试", "标题复用"],
        "summary": "不同平台标题应重写而非截断：小红书靠具体收益，知乎靠问题本身，公众号靠信息密度。",
    },
    # 04 结构与节奏
    {
        "code": "CD-04-01",
        "title": "长文结构：导语—论证—收口",
        "chapter": "04",
        "file": "04-结构与节奏.md",
        "keywords": ["长文", "结构", "小标题", "论证", "公众号结构"],
        "summary": "导语交代为什么现在读、小标题承载并列论点、收口给一个动作。段落超过 250 字在移动端会被跳过。",
    },
    {
        "code": "CD-04-02",
        "title": "笔记结构：钩子—分点—标签",
        "chapter": "04",
        "file": "04-结构与节奏.md",
        "keywords": ["笔记", "小红书结构", "分点", "标签", "emoji"],
        "summary": "首句给结果或反常识，正文 3–6 个短段，每段一个信息点，末尾 3–8 个话题标签。",
    },
    {
        "code": "CD-04-03",
        "title": "口播结构：3 秒钩子—单点推进—收口",
        "chapter": "04",
        "file": "04-结构与节奏.md",
        "keywords": ["口播", "脚本", "短视频", "分镜", "节奏"],
        "summary": "一条视频只讲一个点；每 10–15 秒给一次信息更新；单句不超过 40 字，否则断句困难。",
    },
    {
        "code": "CD-04-04",
        "title": "信息密度的控制",
        "chapter": "04",
        "file": "04-结构与节奏.md",
        "keywords": ["信息密度", "节奏", "啰嗦", "删减"],
        "summary": "同一段里出现两个以上并列论点就拆段；连续三段无具体信息（数字、案例、动作）即压缩。",
    },
    {
        "code": "CD-04-05",
        "title": "排版作为阅读辅助",
        "chapter": "04",
        "file": "04-结构与节奏.md",
        "keywords": ["排版", "留白", "加粗", "分隔", "可读性"],
        "summary": "加粗只标结论与关键数字；每屏一个视觉锚点；不要用三种以上符号体系混排。",
    },
    # 05 一稿多改
    {
        "code": "CD-05-01",
        "title": "改写不是缩写",
        "chapter": "05",
        "file": "05-一稿多改矩阵.md",
        "keywords": ["改写", "缩写", "适配", "复制粘贴"],
        "summary": "改写要保留核心主张与事实，改变的是进入方式、段落粒度与语言密度。直接缩短会丢掉论证链。",
    },
    {
        "code": "CD-05-02",
        "title": "一稿多改的保留项与丢弃项",
        "chapter": "05",
        "file": "05-一稿多改矩阵.md",
        "keywords": ["保留", "丢弃", "改写清单", "核心信息"],
        "summary": "必须保留：核心主张、关键数值、品牌与产品名、行动引导。可丢弃：论证细节、行业背景、引用出处（除知乎）。",
    },
    {
        "code": "CD-05-03",
        "title": "公众号 → 小红书的改写路径",
        "chapter": "05",
        "file": "05-一稿多改矩阵.md",
        "keywords": ["公众号转小红书", "小红书改写", "降维", "口语化"],
        "summary": "从「论证一件事」转为「给一个可执行的结果」；第一人称、短段、结果前置、加标签。",
    },
    {
        "code": "CD-05-04",
        "title": "长文 → 口播脚本的改写路径",
        "chapter": "05",
        "file": "05-一稿多改矩阵.md",
        "keywords": ["长文转脚本", "口播改写", "口语化", "时长"],
        "summary": "只取一个论点扩成 30–60 秒；把书面连接词换成口语停顿；每句一个信息点；末尾给单一行动。",
    },
    # 06 合规红线
    {
        "code": "CD-06-01",
        "title": "绝对化用语的边界",
        "chapter": "06",
        "file": "06-合规红线.md",
        "keywords": ["绝对化用语", "广告法", "最好", "第一", "最"],
        "summary": "《广告法》第九条禁止「国家级」「最高级」「最佳」等。改法：换成有时间范围、有来源的具体事实。",
    },
    {
        "code": "CD-06-02",
        "title": "功效与收益类宣称",
        "chapter": "06",
        "file": "06-合规红线.md",
        "keywords": ["功效", "医疗", "金融收益", "教育培训承诺", "保证"],
        "summary": "非药品器械不得宣称治疗功能；投资收益不得承诺；教育培训不得保证通过率与就业。",
    },
    {
        "code": "CD-06-03",
        "title": "数据引用的最低要求",
        "chapter": "06",
        "file": "06-合规红线.md",
        "keywords": ["数据引用", "来源", "口径", "统计"],
        "summary": "引用数据须注明来源与统计口径与时间；无来源的数据宁可删除，也不要模糊成「据研究」。",
    },
    {
        "code": "CD-06-04",
        "title": "平台外导流的风险",
        "chapter": "06",
        "file": "06-合规红线.md",
        "keywords": ["导流", "微信", "二维码", "站外", "限流"],
        "summary": "多数平台限制站外导流，具体尺度随平台与账号状态变化；优先用平台内承接方式。",
    },
    {
        "code": "CD-06-05",
        "title": "AI 生成内容的披露",
        "chapter": "06",
        "file": "06-合规红线.md",
        "keywords": ["AI生成", "披露", "标注", "署名"],
        "summary": "按平台要求标注 AI 生成或辅助生成；不得虚构作者亲历、测评过程与用户评价。",
    },
    # 07 一致性与交付
    {
        "code": "CD-07-01",
        "title": "跨平台一致性的四项核对",
        "chapter": "07",
        "file": "07-一致性与交付检查.md",
        "keywords": ["一致性", "核对", "跨平台", "冲突"],
        "summary": "实体是否都出现、核心主张是否都覆盖、数值是否被改错、行动引导是否都有。",
    },
    {
        "code": "CD-07-02",
        "title": "发布前的交付检查单",
        "chapter": "07",
        "file": "07-一致性与交付检查.md",
        "keywords": ["交付", "检查单", "发布前", "清单"],
        "summary": "标题合规、正文规格、标签、事实与来源、行动引导、AI 披露六项逐条过一遍。",
    },
    {
        "code": "CD-07-03",
        "title": "常见返工原因",
        "chapter": "07",
        "file": "07-一致性与交付检查.md",
        "keywords": ["返工", "常见错误", "重写", "问题"],
        "summary": "核心主张在改写中丢失、数值被顺手改掉、品牌名写错、标题与正文不对应、标签与内容无关。",
    },
    {
        "code": "CD-07-04",
        "title": "效果复盘该看什么",
        "chapter": "07",
        "file": "07-一致性与交付检查.md",
        "keywords": ["复盘", "数据", "效果", "指标"],
        "summary": "先看渠道匹配度（曝光人群是否为目标人群），再看标题与首屏，最后才看正文；顺序颠倒会误判。",
    },
]

_CODE_RE = re.compile(r"CD-(\d{2})-(\d{2})")


def _score(topic: dict, q: str) -> float:
    """按编号精确度、关键词、标题相似度给出匹配分。"""
    q = q.strip().lower()
    if not q:
        return 0.0

    code_match = _CODE_RE.search(q.upper())
    if code_match:
        if topic["code"].lower() == code_match.group(0).lower():
            return 100.0
        if topic["chapter"] == code_match.group(1):
            return 40.0

    score = 0.0
    if topic["title"].lower() == q:
        score += 80.0
    elif q in topic["title"].lower():
        score += 45.0
    for kw in topic["keywords"]:
        k = kw.lower()
        if k == q:
            score += 30.0
        elif k in q or q in k:
            score += 18.0
    if q in topic["summary"].lower():
        score += 8.0
    # 兜底相似度，避免措辞不同就完全检索不到
    score += SequenceMatcher(None, q, topic["title"].lower()).ratio() * 12.0
    return score


def locate_playbook(query: str, limit: int = 3) -> dict:
    """按关键词、章节号或编号检索方法论条目。"""
    limit = max(1, min(int(limit or 3), 7))
    ranked = sorted(((t, _score(t, query)) for t in TOPICS), key=lambda x: -x[1])
    hits = [t for t, s in ranked if s >= 12.0][:limit]

    if not hits:
        return {
            "query": query,
            "matched": 0,
            "results": [],
            "chapters": [{"code": c["code"], "title": c["title"]} for c in CHAPTERS],
            "summary": f"未检索到与「{query}」直接对应的方法论条目，可按章节浏览或说明需求后按通用方法处理",
        }

    results = []
    for t in hits:
        chapter = next(c for c in CHAPTERS if c["code"] == t["chapter"])
        results.append(
            {
                "code": t["code"],
                "title": t["title"],
                "chapter": f"{chapter['code']} {chapter['title']}",
                "file": t["file"],
                "summary": t["summary"],
                "keywords": t["keywords"],
            }
        )

    return {
        "query": query,
        "matched": len(results),
        "results": results,
        "summary": f"命中 {len(results)} 条：" + "；".join(f"{r['code']} {r['title']}" for r in results),
    }
