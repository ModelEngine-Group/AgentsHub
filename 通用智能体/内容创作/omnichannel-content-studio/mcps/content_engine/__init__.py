# -*- coding: utf-8 -*-
"""全渠道内容分发的确定性规则内核。

只依赖标准库，可脱离 MCP 单独导入与测试：

    from content_engine import check_spec, check_compliance, score_title

模块划分
--------
- ``platforms``    平台规格、体例校验、时长估算
- ``compliance``   合规词库与分级检测
- ``scoring``      标题评分、选题简报校验
- ``consistency``  跨平台一致性核验
- ``topics``       方法论条目索引（CD-xx-xx）
- ``card``         交付卡片渲染
"""

from .card import render_distribution_card
from .compliance import check_compliance, rewrite_safety_list
from .consistency import check_consistency
from .platforms import (
    PLATFORMS,
    SPEC_SOURCE,
    check_spec,
    count_units,
    estimate_duration,
    extract_tags,
    list_platforms,
    resolve_platform,
)
from .scoring import check_brief, score_title
from .topics import CHAPTERS, TOPICS, locate_playbook

__all__ = [
    "PLATFORMS",
    "SPEC_SOURCE",
    "CHAPTERS",
    "TOPICS",
    "check_spec",
    "check_compliance",
    "check_consistency",
    "check_brief",
    "score_title",
    "estimate_duration",
    "count_units",
    "extract_tags",
    "list_platforms",
    "resolve_platform",
    "locate_playbook",
    "render_distribution_card",
    "rewrite_safety_list",
]

__version__ = "0.1.0"
