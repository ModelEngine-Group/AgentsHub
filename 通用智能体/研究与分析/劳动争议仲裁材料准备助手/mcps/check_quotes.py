"""Verify the labor quote matching contract against the running MCP service."""
import argparse
import asyncio
import json
from pathlib import Path

from html import escape

from fastmcp import Client
from httpx import AsyncClient

ROOT = Path(__file__).resolve().parent
LABOR_LAWS = {
    "劳动合同法", "劳动争议调解仲裁法",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）",
    "最高人民法院关于审理劳动争议案件适用法律问题的解释（二）",
}


async def verify(url, form_url):
    articles = json.loads((ROOT / "articles.json").read_text(encoding="utf-8"))
    history = json.loads((ROOT / "repealed_history.json").read_text(encoding="utf-8"))
    rows = [r for r in articles if r["law"] in LABOR_LAWS]
    if {r["law"] for r in rows} != LABOR_LAWS or len(rows) != 227:
        raise ValueError("劳动争议基础快照数量有变化，请重新核实官方来源")
    nchecks = 0
    headings = {"full_article": "整条正文一致", "excerpt": "匹配连续节选", "no_match": "与指定条文不匹配",
                "archived_only": "仅匹配已废止的原第1款", "article_not_found": "本库未收录",
                "insufficient_input": "请提供包含字词或数字的待核正文"}
    async with Client(url) as client, AsyncClient(trust_env=False) as http:
        async def check(law, number, text, expected, row=None):
            nonlocal nchecks
            answer = await client.call_tool("verify_statute_quote", {"law": law, "article": number, "quote": text})
            result = answer.structured_content
            if (result["match_kind"], result["verified"]) != (expected, expected in ("full_article", "excerpt")):
                raise AssertionError((law, number, expected, result["match_kind"]))
            if row and (result["url"], result["text"]) != (row["url"], row["text"]):
                raise AssertionError(f"来源或返回正文不一致：{law} 第{number}条")
            if form_url:
                page = await http.post(form_url, data={"law": law, "article": str(number), "quote": text})
                page.raise_for_status()
                panel = page.text.partition('<section aria-live="polite">')[2].partition('</section>')[0]
                if headings[expected] not in panel or (row and escape(row["url"]) not in panel):
                    raise AssertionError((law, number, expected, "form"))
                if (expected == "full_article" and row and
                        escape(row["text"]).replace("\n", "<br>") not in panel):
                    raise AssertionError((law, number, "full text missing"))
                if text == "提前七日通知用人单位" and "引文为“三”" in panel:
                    raise AssertionError("差异方向错误")
                if text == "提前七日通知用人单位" and "引文为“七”，原文为“三”" not in panel:
                    raise AssertionError("未识别七与三的唯一替换")
                if expected == "archived_only":
                    old = result["matched_history"]
                    if old["historical_paragraph"]["effective_until_exclusive"] not in panel or old["amendment"]["url"] not in panel:
                        raise AssertionError("表单缺少废止日期或官方依据")
            nchecks += 1
            return result

        for row in rows:
            text = row["text"]
            if "※" in text or len(text) < 2:
                raise ValueError("需要选择新的改字样例")
            await check(row["law"], row["article"], text, "full_article", row)
            await check(row["law"], row["article"], text[:-1], "excerpt", row)
            i = len(text) // 2
            await check(row["law"], row["article"], text[:i] + "※" + text[i + 1:], "no_match", row)

        args = ("劳动合同法", 37)
        for text, expected in [
            ("提前三日通知用人单位", "excerpt"), ("提前七日通知用人单位", "no_match"),
            ("提前三 日\n通知用人单位", "excerpt"), ("提前三日，通知用人单位", "no_match"),
            ("提前3日通知用人单位", "no_match"), (" \n ", "insufficient_input"), ("，。", "insufficient_input"),
        ]:
            await check(*args, text, expected)
        await check("劳动合同法", 38, "提前三日通知用人单位", "no_match")
        await check("劳动合同法", 999, "提前三日通知用人单位", "article_not_found")
        for old in history:
            result = await check(old["law"], old["article"], old["text"], "archived_only")
            if (result["matched_history"]["historical_paragraph"]["effective_until_exclusive"] != old["effective_until_exclusive"]
                    or result["matched_history"]["amendment"]["url"] != old["status_source"]):
                raise AssertionError("旧款失效边界或来源不一致")
    print(f"{len(rows)} articles, {nchecks} MCP checks passed" + (f", {nchecks} form checks passed" if form_url else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://cn-statutes-library:8091/mcp")
    parser.add_argument("--form-url", help="Also replay each input against the browser form")
    cfg = parser.parse_args()
    asyncio.run(verify(cfg.url, cfg.form_url))
