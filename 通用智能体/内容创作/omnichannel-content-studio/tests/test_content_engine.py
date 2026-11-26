# -*- coding: utf-8 -*-
"""content_engine 单元测试。

覆盖范围
--------
计数口径、平台解析、体例校验、合规检测（含豁免与去重）、标题评分、选题简报、
跨平台一致性、时长估算、交付卡片、方法论索引与讲义对齐。

其中四组是**回归测试**，对应开发中实际踩到的缺陷，改动相关逻辑时不应放松：
1. ``TestComplianceDedup``    同一处命中被长短词重复报出
2. ``TestTitleScoreEmpty``    空标题仍拿到 20 分保底
3. ``TestConsistencyVariant`` 正确文本的子串被误判为错别字
4. ``TestCardSeverity``       单平台必改项被整体判成「不可继续」

运行：python -m unittest test_content_engine -v
"""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mcps"))

from content_engine import (  # noqa: E402
    PLATFORMS,
    TOPICS,
    CHAPTERS,
    check_brief,
    check_compliance,
    check_consistency,
    check_spec,
    count_units,
    estimate_duration,
    extract_tags,
    list_platforms,
    locate_playbook,
    render_distribution_card,
    resolve_platform,
    score_title,
)


class TestCountUnits(unittest.TestCase):
    def test_chinese_chars(self):
        self.assertEqual(count_units("内容分发")["cjk"], 4)

    def test_mixed(self):
        r = count_units("2024 年 data 报告")
        self.assertEqual(r["cjk"], 3)      # 年 报 告
        self.assertEqual(r["numbers"], 1)  # 2024
        self.assertEqual(r["total"], 5)

    def test_empty(self):
        self.assertEqual(count_units("")["total"], 0)
        self.assertEqual(count_units("   ")["total"], 0)

    def test_numbers_not_double_counted(self):
        # "2024" 不应既算数字又算英文
        r = count_units("2024")
        self.assertEqual(r["words"], 0)
        self.assertEqual(r["total"], 1)


class TestResolvePlatform(unittest.TestCase):
    def test_chinese_aliases(self):
        for name, key in [("公众号", "wechat"), ("小红书", "xiaohongshu"), ("知乎", "zhihu"),
                          ("抖音", "douyin"), ("B站", "bilibili"), ("短视频", "douyin")]:
            self.assertEqual(resolve_platform(name), key, name)

    def test_english_aliases(self):
        self.assertEqual(resolve_platform("XHS"), "xiaohongshu")
        self.assertEqual(resolve_platform("wechat"), "wechat")

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            resolve_platform("微博")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            resolve_platform("")

    def test_list_platforms_five(self):
        self.assertEqual(len(list_platforms()), 5)


class TestSpec(unittest.TestCase):
    def _wechat_body(self, n=1200):
        para = "这是一段用于测试的正文内容，主要验证字数统计与结构检查是否正确工作。"
        return "## 一、问题\n\n" + para * (n // 30) + "\n\n## 二、方案\n\n" + para * 2

    def test_wechat_pass(self):
        r = check_spec("wechat", title="3 个方法提升公众号打开率", body=self._wechat_body())
        self.assertIn(r["verdict"], ("pass", "pass_with_notes"))
        self.assertGreaterEqual(r["stats"]["body_chars"], 800)

    def test_body_too_short_warns_not_blocks(self):
        """下限是信息量经验线，不阻断发布。"""
        r = check_spec("wechat", title="测试标题长度足够", body="太短")
        self.assertEqual(r["verdict"], "needs_revision")
        self.assertTrue(any(i["field"] == "body" and i["level"] == "warn" for i in r["issues"]))

    def test_body_over_limit_blocks(self):
        r = check_spec("xiaohongshu", title="小户型净水器怎么选", body="正文内容" * 300)
        self.assertEqual(r["verdict"], "block")
        self.assertTrue(any(i["field"] == "body" and i["level"] == "block" for i in r["issues"]))

    def test_title_over_limit_blocks(self):
        long_title = "这" * 30
        r = check_spec("xiaohongshu", title=long_title, body="正文" * 100)
        self.assertEqual(r["verdict"], "block")
        self.assertTrue(any(i["field"] == "title" and i["level"] == "block" for i in r["issues"]))

    def test_xhs_requires_tags(self):
        r = check_spec("xiaohongshu", title="通勤妆分享", body="第一段\n\n第二段\n\n第三段\n\n第四段\n\n第五段")
        self.assertTrue(any(i["field"] == "tags" and i["level"] == "block" for i in r["issues"]))

    def test_xhs_tags_counted(self):
        body = "正文内容" * 20 + "\n\n#通勤妆 #早八 #学生党"
        r = check_spec("xiaohongshu", title="通勤妆分享实测", body=body)
        self.assertEqual(r["stats"]["tags"], 3)

    def test_spec_source_declared(self):
        r = check_spec("zhihu", title="如何评价小户型净水器", body="结论先行。" * 200)
        self.assertIn("经验值", r["spec_source"])

    def test_empty_body_and_title(self):
        r = check_spec("douyin")
        self.assertEqual(r["verdict"], "block")
        fields = {i["field"] for i in r["issues"]}
        self.assertIn("title", fields)
        self.assertIn("body", fields)


class TestExtractTags(unittest.TestCase):
    def test_hash_tags(self):
        self.assertEqual(extract_tags("内容 #净水器 #小户型"), ["净水器", "小户型"])

    def test_dedup(self):
        self.assertEqual(extract_tags("#A #A #B"), ["A", "B"])

    def test_none(self):
        self.assertEqual(extract_tags("没有标签"), [])


class TestCompliance(unittest.TestCase):
    def test_absolute_words_block(self):
        r = check_compliance("这是最好的产品")
        self.assertEqual(r["verdict"], "block")
        self.assertEqual(r["hits"][0]["word"], "最好")

    def test_exemption_last_and_first_step(self):
        r = check_compliance("最后总结一下，第一步先做数据清理，最近三天数据稳定")
        self.assertEqual(r["verdict"], "pass", [h["word"] for h in r["hits"]])

    def test_fake_promise(self):
        r = check_compliance("包过，无效退款，零风险稳赚")
        words = {h["word"] for h in r["hits"]}
        self.assertTrue({"包过", "无效退款", "零风险", "稳赚"} <= words)

    def test_medical_claim_is_warn(self):
        r = check_compliance("本品可治疗失眠")
        self.assertEqual(r["verdict"], "needs_revision")
        self.assertEqual(r["hits"][0]["level"], "warn")

    def test_offsite_redirect_is_info(self):
        r = check_compliance("加微信领取资料")
        self.assertEqual(r["verdict"], "pass_with_notes")
        self.assertEqual(r["hits"][0]["level"], "info")

    def test_strict_promotes_info(self):
        r = check_compliance("加微信领取资料", strict=True)
        self.assertEqual(r["verdict"], "needs_revision")

    def test_clean_text(self):
        r = check_compliance("这篇文章整理了三个投放归因方法，附示例数据与来源。")
        self.assertEqual(r["verdict"], "pass")

    def test_empty_text(self):
        self.assertEqual(check_compliance("")["verdict"], "empty")

    def test_hit_has_context_and_law(self):
        r = check_compliance("我们的产品是行业第一品牌")
        hit = r["hits"][0]
        self.assertIn("行业第一", hit["context"])
        self.assertIn("广告法", hit["law"])


class TestComplianceDedup(unittest.TestCase):
    """回归：同一处命中曾被长短词重复报出。"""

    def test_best_does_not_also_report_zui(self):
        r = check_compliance("这是今年最好的选择")
        self.assertEqual([h["word"] for h in r["hits"]], ["最好"])

    def test_overlapping_phrases_keep_longest(self):
        r = check_compliance("行业第一品牌，100%有效")
        words = [h["word"] for h in r["hits"]]
        self.assertIn("行业第一", words)
        self.assertNotIn("第一品牌", words)
        self.assertNotIn("第一", words)
        self.assertIn("100%", words)

    def test_no_more_than_one_hit_per_span(self):
        r = check_compliance("全网最低价，绝对值得")
        positions = [h["position"] for h in r["hits"]]
        self.assertEqual(len(positions), len(set(positions)))


class TestTitleScore(unittest.TestCase):
    def test_empty_title_scores_zero(self):
        r = score_title("", "wechat")
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(r["dimensions"], [])

    def test_whitespace_title_scores_zero(self):
        self.assertEqual(score_title("   ", "wechat")["score"], 0.0)

    def test_good_title_high(self):
        r = score_title("2026 年小红书笔记打开率实测：3 个反常识结论", "xiaohongshu", "打开率")
        self.assertGreaterEqual(r["score"], 78)

    def test_vague_title_low(self):
        r = score_title("关于内容创作的一些思考", "wechat")
        self.assertLess(r["score"], 45)

    def test_dims_sum_equals_score(self):
        r = score_title("3 个方法，让公众号打开率提升一倍", "wechat", "打开率")
        self.assertAlmostEqual(sum(d["score"] for d in r["dimensions"]), r["score"], places=1)

    def test_keyword_boosts_specificity(self):
        with_kw = score_title("为什么你的小红书笔记没人看？", "xiaohongshu", "小红书")
        without = score_title("为什么你的小红书笔记没人看？", "xiaohongshu", "")
        self.assertGreater(with_kw["score"], without["score"])

    def test_over_limit_title_penalized(self):
        r = score_title("这" * 40, "xiaohongshu")
        length_dim = next(d for d in r["dimensions"] if d["name"] == "长度合规")
        self.assertEqual(length_dim["score"], 0.0)

    def test_suggestions_present(self):
        r = score_title("内容创作", "wechat")
        self.assertTrue(r["suggestions"])


class TestBrief(unittest.TestCase):
    def _full(self):
        return {
            "target_audience": "刚接手投放的 0–2 年运营，KPI 压在获客成本上",
            "core_message": "停投前先做归因分解，否则无法判断是素材还是人群问题",
            "supporting_points": ["12 个账户 A/B 测试记录", "行业均值对比", "归因漏斗拆解示例"],
            "cta": "评论区回复「归因」领取模板",
            "differentiator": "基于 12 个账户的一手复盘数据",
        }

    def test_ready(self):
        self.assertEqual(check_brief(self._full())["verdict"], "ready")

    def test_missing_blocks(self):
        r = check_brief({"target_audience": "运营"})
        self.assertEqual(r["verdict"], "blocked")
        self.assertGreaterEqual(len(r["missing"]), 3)

    def test_too_short_is_weak(self):
        brief = self._full()
        brief["cta"] = "收藏"
        r = check_brief(brief)
        self.assertEqual(r["verdict"], "needs_completion")
        self.assertTrue(any(w["field"] == "cta" for w in r["weak"]))

    def test_placeholder_value_counts_as_missing(self):
        brief = self._full()
        brief["differentiator"] = "TBD"
        r = check_brief(brief)
        self.assertEqual(r["verdict"], "blocked")

    def test_single_supporting_point_weak(self):
        brief = self._full()
        brief["supporting_points"] = "只有一个案例"
        r = check_brief(brief)
        self.assertEqual(r["verdict"], "needs_completion")

    def test_coverage_reported(self):
        r = check_brief(self._full())
        self.assertAlmostEqual(r["coverage"], 1.0)


class TestConsistency(unittest.TestCase):
    def test_consistent(self):
        r = check_consistency(
            {"wechat": {"body": "轻氧净水器 1299 元，滤芯 12 个月。"},
             "douyin": {"body": "轻氧净水器 1299 元，滤芯 12 个月。"}},
            entities=["轻氧净水器"],
            key_message="滤芯一年一换 1299 元",
        )
        self.assertEqual(r["verdict"], "consistent")

    def test_entity_missing(self):
        r = check_consistency(
            {"wechat": {"body": "轻氧净水器 1299 元"}, "xiaohongshu": {"body": "净水器很好用"}},
            entities=["轻氧净水器"],
        )
        self.assertTrue(any(i["category"] == "实体缺失" for i in r["issues"]))

    def test_cta_missing(self):
        r = check_consistency(
            {"wechat": {"body": "内容 A"}, "douyin": {"body": "内容 B"}}, cta="评论区留言"
        )
        self.assertTrue(any(i["category"] == "行动引导缺失" for i in r["issues"]))

    def test_low_coverage_flagged(self):
        r = check_consistency(
            {"wechat": {"body": "小户型省心，滤芯一年一换，1299 元"},
             "douyin": {"body": "随便说说"}},
            key_message="小户型省心，滤芯一年一换，1299 元",
        )
        self.assertTrue(any(i["category"] == "核心信息缺失" for i in r["issues"]))

    def test_numeric_difference_is_info(self):
        r = check_consistency(
            {"wechat": {"body": "耗电 0.8 度"}, "xiaohongshu": {"body": "耗电 1.2 度"}},
        )
        self.assertTrue(any(i["category"] == "数值仅部分平台出现" for i in r["issues"]))

    def test_empty_variants_raises(self):
        with self.assertRaises(ValueError):
            check_consistency({})

    def test_string_payload_accepted(self):
        r = check_consistency({"wechat": "纯文本内容", "zhihu": "纯文本内容"})
        self.assertIn(r["verdict"], ("consistent", "pass_with_notes"))


class TestConsistencyVariant(unittest.TestCase):
    """回归：正确文本的子串曾被误判为错别字。"""

    def test_substring_not_reported(self):
        r = check_consistency(
            {"wechat": {"body": "轻氧净水器实测：轻氧净水效果好"}},
            entities=["轻氧净水器"],
        )
        self.assertFalse(any(i["category"] == "疑似错别字" for i in r["issues"]),
                         [i["message"] for i in r["issues"]])

    def test_real_typo_reported(self):
        r = check_consistency(
            {"wechat": {"body": "轻氧净水器"}, "xiaohongshu": {"body": "轻养净水器"}},
            entities=["轻氧净水器"],
        )
        typos = [i for i in r["issues"] if i["category"] == "疑似错别字"]
        self.assertTrue(typos)
        self.assertIn("轻养净水器", typos[0]["detail"])

    def test_cross_word_window_not_reported(self):
        """回归：『轻氧净水效果好』中滑出的『轻氧净水效』曾被判为错别字。"""
        r = check_consistency(
            {"wechat": {"body": "轻氧净水器实测：轻氧净水效果好"}},
            entities=["轻氧净水器"],
        )
        self.assertFalse(any(i["category"] == "疑似错别字" for i in r["issues"]),
                         [i["message"] for i in r["issues"]])

    def test_end_char_typo_is_known_limitation(self):
        """已知局限：首尾单字差异不报，避免与滑动窗口边界混淆。"""
        r = check_consistency(
            {"wechat": {"body": "轻氧净水汽用了一年"}}, entities=["轻氧净水器"]
        )
        self.assertFalse(any(i["category"] == "疑似错别字" for i in r["issues"]))


class TestDuration(unittest.TestCase):
    def test_speech_rate(self):
        r = estimate_duration("这是一句口播。" * 60, "douyin", "speech")
        self.assertEqual(r["rate_per_minute"], 260)
        self.assertTrue(40 <= r["seconds"] <= 120)

    def test_reading_mode(self):
        r = estimate_duration("内容" * 400, "wechat", "reading")
        self.assertEqual(r["rate_per_minute"], 400)

    def test_empty(self):
        self.assertEqual(estimate_duration("", "douyin")["seconds"], 0.0)

    def test_advice_short(self):
        r = estimate_duration("短句。", "douyin", "speech")
        self.assertIn("过短", r["advice"])


class TestCard(unittest.TestCase):
    ROWS_OK = [
        {"platform": "wechat", "title_chars": 18, "body_chars": 1500,
         "spec_verdict": "pass", "compliance_verdict": "pass", "title_score": 82},
        {"platform": "xiaohongshu", "title_chars": 14, "body_chars": 420,
         "spec_verdict": "pass", "compliance_verdict": "pass", "title_score": 76},
    ]

    def test_all_pass_is_ready(self):
        self.assertEqual(render_distribution_card(self.ROWS_OK)["status"], "ready")

    def test_markdown_has_table(self):
        md = render_distribution_card(self.ROWS_OK)["markdown"]
        self.assertIn("| 渠道 |", md)
        self.assertIn("微信公众号", md)

    def test_empty_rows(self):
        self.assertEqual(render_distribution_card([])["status"], "empty")

    def test_todos_collected(self):
        rows = [dict(self.ROWS_OK[0], compliance_verdict="block",
                     compliance_hits=[{"word": "最好", "suggestion": "删去绝对化用语"}])]
        r = render_distribution_card(rows)
        self.assertTrue(any("最好" in t for t in r["todos"]))


class TestCardSeverity(unittest.TestCase):
    """回归：单平台必改项曾被整体判成 blocked（不可继续）。"""

    def test_block_is_fixable_not_blocked(self):
        rows = [{"platform": "wechat", "spec_verdict": "block", "compliance_verdict": "pass"}]
        self.assertEqual(render_distribution_card(rows)["status"], "needs_fix")

    def test_precondition_failure_is_blocked(self):
        rows = [{"platform": "wechat", "spec_verdict": "blocked"}]
        self.assertEqual(render_distribution_card(rows)["status"], "blocked")


class TestTopics(unittest.TestCase):
    def test_codes_unique(self):
        codes = [t["code"] for t in TOPICS]
        self.assertEqual(len(codes), len(set(codes)))

    def test_code_format(self):
        for t in TOPICS:
            self.assertRegex(t["code"], r"^CD-\d{2}-\d{2}$")

    def test_chapter_exists(self):
        chapter_codes = {c["code"] for c in CHAPTERS}
        for t in TOPICS:
            self.assertIn(t["chapter"], chapter_codes, t["code"])

    def test_file_exists(self):
        for t in TOPICS:
            path = ROOT / "knowledge" / t["file"]
            self.assertTrue(path.exists(), f"缺少讲义文件：{t['file']}")

    def test_heading_matches_topic(self):
        """讲义里必须有同名 `## CD-xx-xx` 标题，否则模型引用的编号会指向空处。"""
        for t in TOPICS:
            text = (ROOT / "knowledge" / t["file"]).read_text(encoding="utf-8")
            self.assertRegex(text, rf"(?m)^##\s+{re.escape(t['code'])}\s", f"{t['code']} 未在讲义中出现")

    def test_locate_exact_code(self):
        r = locate_playbook("CD-03-01", 3)
        self.assertEqual(r["results"][0]["code"], "CD-03-01")

    def test_locate_keyword(self):
        r = locate_playbook("绝对化用语", 3)
        self.assertTrue(any(x["code"].startswith("CD-06") for x in r["results"]))

    def test_locate_chinese_query(self):
        r = locate_playbook("标题怎么写", 3)
        self.assertGreaterEqual(r["matched"], 1)
        self.assertTrue(r["results"][0]["code"].startswith("CD-03"))

    def test_locate_unknown_returns_empty(self):
        r = locate_playbook("zzzzz不存在的主题qqqqq", 3)
        self.assertEqual(r["matched"], 0)
        self.assertEqual(r["results"], [])

    def test_limit_clamped(self):
        self.assertLessEqual(locate_playbook("标题", 99)["matched"], 7)


class TestPlatformTable(unittest.TestCase):
    def test_all_have_required_keys(self):
        for key, meta in PLATFORMS.items():
            for field in ("display", "body_chars", "title_chars", "tags", "tone", "reading_rate"):
                self.assertIn(field, meta, f"{key} 缺少 {field}")

    def test_sweet_range_within_limits(self):
        for key, meta in PLATFORMS.items():
            lo, hi = meta["body_chars"]["sweet"]
            self.assertLessEqual(lo, meta["body_chars"]["max"], key)
            self.assertLessEqual(hi, meta["body_chars"]["max"], key)
            self.assertGreater(lo, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
