"""Read-only MCP tools for the local Nexent statute collection."""
import calendar
import hashlib
import logging
from threading import Lock
from time import monotonic
import json
from datetime import date
import os
import re
from pathlib import Path

import requests
from fastmcp import FastMCP
from quote_form import register_form
from retrieval_plan import law_key, plan_query

root = Path(__file__).parent
rows = json.loads((root / "articles.json").read_text(encoding="utf-8"))
api_base = os.getenv("NEXENT_CONFIG_URL", "http://nexent-config:5010").rstrip("/")
state = Path(os.getenv("LAW_STATE_DIR", "/state"))
indices = json.loads((state / "index.json").read_text(encoding="utf-8"))
index = indices["index"]
case_state = state / "case-index.json"
case_index = (json.loads(case_state.read_text(encoding="utf-8"))["index"]
              if case_state.exists() else indices.get("case_index"))
case_rows = json.loads((root / "cases.json").read_text(encoding="utf-8"))
case_by_title = {row["title"]: row for row in case_rows}
records = {(r["law"], r["article"]): r for r in rows}

# Ignore Chinese sentence punctuation and layout only for candidate retrieval.
# Verbatim verification still compares against the original article text.
_PASSAGE_SEPARATORS = re.compile(r"[\s，。；、：“”‘’！？（）]+")
passages = [(_PASSAGE_SEPARATORS.sub("", row["text"]), row) for row in rows]


def unique_passage(query):
    compact = _PASSAGE_SEPARATORS.sub("", query)
    if not re.fullmatch(r"[\u3400-\u9fff]{16,240}", compact):
        return None
    hits = (row for body, row in passages if compact in body)
    first = next(hits, None)
    return first if first is not None and next(hits, None) is None else None

# Resolve documented changes once, outside both search indices and current quote matching.
version_history = {}
for archived in json.loads((root / "repealed_history.json").read_text(encoding="utf-8")):
    key = (archived["law"], archived["article"])
    current = records[key]
    amendment = records[(archived["amendment_law"], archived["amendment_article"])]
    if archived["status_source"] != amendment["url"] or current["url"] != archived["url"]:
        raise ValueError(f"条款历史记录与来源不符：{key}")
    version_history.setdefault(key, []).append({
        "historical_paragraph": {k: archived[k] for k in (
            "paragraph", "text", "status", "effective_from", "effective_until_exclusive", "url")},
        "amendment": {k: amendment[k] for k in ("law", "article", "text", "url", "effective_from")},
    })


def version_record(record: dict) -> dict:
    changes = version_history.get((record["law"], record["article"]))
    return {**record, "version_history": changes} if changes else record


# Keep editorial reading guidance separate from text used for verbatim verification.
dismissal_rule = records.get((law_key("劳动争议解释一"), 44))
if dismissal_rule:
    dismissal_rule["reading_note"] = (
        "编辑核验提示（非条文原句）：先判断单位作出解除决定这一事实是否有争议。"
        "单位否认曾口头辞退时，主张被辞退的一方先提供有关线索或初步证据；"
        "双方承认单位已作决定或已有证据证明决定存在时，再按本条审查单位所提解除理由和程序的举证。"
        "区分当事人陈述、持有证据及控制证据的主体，结合《劳动争议调解仲裁法》第六条核查。")
    dismissal_rule["reading_sources"] = [
        records[("劳动争议调解仲裁法", 6)]["url"],
        "https://www.sdcourt.gov.cn/jningweisfy/385991/385992/8001357/index.html",
    ]
performance_rule = records[("劳动合同法", 40)]
performance_rule["reading_note"] = (
    "编辑提示：第二项须核实岗位职责、履职表现、培训或调岗及其后能否胜任。"
    "销售数字、质量记录、返工记录、具体工作实例等，按岗位均可作为待核材料。"
    "该项没有规定所有岗位必须预设量化指标；末位排名本身不足以证明不能胜任。")
performance_rule["reading_sources"] = [performance_rule["url"], case_by_title[
    "指导案例18号：中兴通讯（杭州）有限责任公司诉王鹏劳动合同纠纷案"]["url"]]
article_numbers = {(r["law"], r["heading"]): r["article"] for r in rows}
law_names = sorted({r["law"] for r in rows}, key=len, reverse=True)
mcp = FastMCP("Mainland China statute library")

# Retain the original wording around 款/项 and ranges, so the caller can
# distinguish a reference to part of an article from a reference to all of it.
numerals = r"[零一二三四五六七八九十百千]+"
article_pattern = rf"第{numerals}条"
subdivision = rf"第{numerals}[款项]"
point = rf"{article_pattern}(?:{subdivision}(?:(?:、|和|或|至){subdivision})*)*"
joiner = r"(?:以及|或者|、|和|或|及|至|到)"
known_law = "|".join(map(re.escape, law_names))
citations = re.compile(
    rf"(?P<law>本法|本条例|本解释|《[^《》\n]{{1,70}}》|(?:中华人民共和国)?(?:{known_law}))"
    rf"(?:[（(]法释〔[0-9]{{4}}〕[0-9]+号[）)])?\s*(?P<points>{point}(?:\s*{joiner}\s*{point})*)"
)


def missing_article(law: str, article: int) -> dict:
    return {"found": False, "law": law, "article": article, "message": "本库没有该条文，请核对法名、条号或馆藏范围。"}


def cited_articles(record: dict, limit: int = 4) -> dict:
    """Resolve one hop from an explicit article reference in this snapshot."""
    references = []
    seen = set()
    unavailable = []
    for match in citations.finditer(record["text"]):
        raw = match["law"]
        target = record["law"] if raw in ("本法", "本条例", "本解释") else law_key(raw)
        previous_number = None
        previous_end = 0
        points = match["points"]
        for item in re.finditer(article_pattern, points):
            heading = item[0]
            number = article_numbers.get((target, heading))
            if number is None:
                absent = target + heading
                if absent not in unavailable:
                    unavailable.append(absent)
            else:
                separator = points[previous_end:item.start()].strip()
                start = previous_number + 1 if previous_number and separator in ("至", "到") and previous_number < number else number
                for n in range(start, number + 1):
                    key = (target, n)
                    if key in seen or key == (record["law"], record["article"]):
                        continue
                    seen.add(key)
                    if len(references) < limit:
                        record_ref = records[key]
                        reference = {"citation_in_source": match[0], "record": record_ref}
                        if record_ref.get("status_note"):
                            reference["target_version_note"] = record_ref["status_note"]
                        references.append(reference)
            previous_number = number
            previous_end = item.end()
    return {"cited": references, "additional_cited_count": len(seen) - len(references), "outside_snapshot": unavailable[:6]}


@mcp.tool
def list_legal_sources() -> list[dict]:
    """列出本地法条快照名称、版本、条数和官方来源。是否有后续修法需另行核实。"""
    return [
        {**{k: r[k] for k in ("law", "version", "url", "retrieved")},
         "article_count": sum(item["law"] == r["law"] for item in rows)}
        for r in rows if r["article"] == 1
    ]


@mcp.tool
def lookup_statute(law: str, article: int) -> dict:
    """输入法名和条号查原文。有已收录的按款变动时，一次附现行正文、旧款全文、失效日、修法原文及两个官方链接。"""
    record = records.get((law_key(law), article))
    return version_record(record) if record else missing_article(law, article)


def _date_span(value: str) -> tuple[date, date]:
    """Keep the precision of the date the user supplied."""
    chinese = re.fullmatch(r"([0-9]{4})年(?:([0-9]{1,2})月(?:([0-9]{1,2})[日号])?)?", value)
    if chinese:
        year, month, day = chinese.groups()
        value = year + (f"-{int(month):02d}" if month else "") + (f"-{int(day):02d}" if day else "")
    if re.fullmatch(r"[0-9]{4}", value):
        year = int(value)
        return date(year, 1, 1), date(year, 12, 31)
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        first = date.fromisoformat(value + "-01")
        return first, first.replace(day=calendar.monthrange(first.year, first.month)[1])
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("日期格式须为 YYYY、YYYY-MM 或 YYYY-MM-DD")
    day = date.fromisoformat(value)
    return day, day


@mcp.tool
def statute_version_card(law: str, article: int, on_date: str = "", compare_date: str = "") -> str:
    """为已完整归档的按款变更生成可直接答复的效力时间线、两款原文及官方依据。on_date 与 compare_date 原样摘录提问中的日期（如 2025年10月）；不要补日。仅回答文本状态；超出已核实记录时返回空串。"""
    key = (law_key(law), article)
    record = records.get(key)
    changes = version_history.get(key, [])
    if not record or len(changes) != 1 or len(record.get("active_paragraphs", [])) != 1:
        return ""
    previous = changes[0]["historical_paragraph"]
    amendment = changes[0]["amendment"]
    start = date.fromisoformat(previous["effective_from"])
    repeal = date.fromisoformat(previous["effective_until_exclusive"])
    snapshot = date.fromisoformat(record["retrieved"])
    retained_start = date.fromisoformat(record["effective_from"])
    if start != retained_start or repeal.isoformat() != amendment["effective_from"]:
        return ""
    old = f"原第{previous['paragraph']}款"
    retained = f"原第{record['active_paragraphs'][0]}款"
    lines = [f"**版本核对**　《{record['law']}》{record['heading']}"]
    for value in dict.fromkeys(v for v in (on_date, compare_date) if v):
        try:
            first, last = _date_span(value)
        except ValueError:
            return ""
        if last > snapshot:
            lines.append(f"{value} 超出本库核验日期 {snapshot}，需核对该日期的官方文本。")
        elif last < start:
            lines.append(f"{value}：本解释尚未施行。")
        elif first < start:
            lines.append(f"{value} 涵盖本解释施行前后的时间，请按下列生效日期区分。")
        elif last < repeal:
            lines.append(f"{value}：两款当时均有效。")
        elif first < repeal:
            lines.append(f"{value} 涵盖 {repeal} 的变更，须按下列日期区分。")
        else:
            lines.append(f"{value}：{old}已废止，{retained}保留。")
    lines += [f"- {old}自 {start} 施行，自 {repeal} 起废止。历史原文：“{previous['text']}”",
              f"- {retained}自 {retained_start} 施行，截至 {snapshot} 仍保留。原文：“{record['text']}”",
              f"变动依据为《{amendment['law']}》第{amendment['article']}条。"
              f"[原条文]({record['url']}) · [废止依据]({amendment['url']})",
              f"以上为条文状态；个案能否适用{retained}，仍需符合该款写明的主体与事实条件。"]
    return "\n\n".join(lines)


@mcp.tool
def statute_context(law: str, article: int, include_neighbors: bool = False) -> dict:
    """核对例外、引致条款时读取主条文及其中明确引用的最多四条原文。需要相邻语境时传 include_neighbors=true。邻条仅供阅读，适用性需结合事实。"""
    name = law_key(law)
    record = records.get((name, article))
    if record is None:
        return missing_article(law, article)
    neighbors = []
    if include_neighbors:
        neighbors = [records[(name, n)] for n in (article - 1, article + 1) if (name, n) in records]
    return {"primary": version_record(record), **cited_articles(record), "neighbors": neighbors,
            "scope_note": "仅展开正文中明确指向法名与条号的一层引用。请按原文限定的款项、事实和时间判断；相邻条文不当然适用。"}


def _match_quote(law: str, article: int, quote: str) -> dict:
    key = (law_key(law), article)
    record = records.get(key)
    if record is None:
        return {**missing_article(law, article), "verified": False, "match_kind": "article_not_found"}
    result = {**record, "verified": False}
    fragment = "".join(quote.split())
    if not any(c.isalnum() for c in fragment):
        return {**result, "match_kind": "insufficient_input", "message": "请提供包含字词或数字的待核正文。"}
    body = "".join(record["text"].split())
    if fragment == body:
        return {**result, "verified": True, "match_kind": "full_article", "message": "引文与本库该条完整正文一致。"}
    if fragment in body:
        return {**result, "verified": True, "match_kind": "excerpt", "message": "引文为本库该条正文的连续片段。"}
    for change in version_history.get(key, []):
        old = change["historical_paragraph"]
        if fragment in "".join(old["text"].split()):
            return {**result, "match_kind": "archived_only", "matched_history": change,
                    "message": f"引文仅匹配本库归档的原第{old['paragraph']}款，自 {old['effective_until_exclusive']} 起废止。"}
    return {**result, "match_kind": "no_match", "message": "引文与指定条文的本库正文不匹配，请对照原文。"}


@mcp.tool
def verify_statute_quote(law: str, article: int, quote: str) -> dict:
    """核对用户原样提供的正文引文（不含条号）。忽略空白，保留字词、数字和标点。区分整条、连续片段、仅匹配废止款、未匹配和资料不足。"""
    return _match_quote(law, article, quote)


def _single_substitution(fragment: str, body: str):
    """Identify an unambiguous equal-length passage differing at exactly one character."""
    if not 2 <= len(fragment) <= len(body):
        return None
    only = None
    for start in range(len(body) - len(fragment) + 1):
        difference = None
        for offset, letter in enumerate(fragment):
            actual = body[start + offset]
            if actual != letter:
                if difference is not None:
                    break
                difference = (offset, letter, actual)
        else:
            if difference is not None:
                passage = body[start:start + len(fragment)]
                candidate = (passage, *difference)
                if only and only != candidate:
                    return None
                only = candidate
    return only


# Repeated calls from chat share only derived answers for known public articles.
# The key contains a digest of the whitespace-normalized quote, never its raw text.
_card_cache = {}
_card_lock = Lock()
_card_log = logging.getLogger("statutes.quote")


@mcp.tool
def labor_quote_card(law: str, article: int, quote: str) -> str:
    """纯引文核对的最终答复。传入用户的原始引文，直接将返回的 Markdown 交给 final_answer。"""
    title = law_key(law)
    if (title, article) not in records:
        return _quote_card(law, article, quote)
    digest = hashlib.sha256("".join(quote.split()).encode("utf-8")).digest()
    key = (title, article, digest)
    with _card_lock:
        now = monotonic()
        while _card_cache:
            oldest = next(iter(_card_cache))
            if _card_cache[oldest][0] > now:
                break
            del _card_cache[oldest]
        item = _card_cache.get(key)
        if item:
            _card_log.info("quote card reused")
            return item[1]
        rendered = _quote_card(title, article, quote)
        if len(_card_cache) >= 128:
            del _card_cache[next(iter(_card_cache))]
        _card_cache[key] = (now + 120, rendered)
        _card_log.info("quote card calculated")
        return rendered


def _quote_card(law: str, article: int, quote: str) -> str:
    result = _match_quote(law, article, quote)
    kind = result["match_kind"]
    if kind == "article_not_found":
        return f"本库未收录《{law}》第{article}条，无法核验这段引文。请核对法名、条号或提供官方文本。"
    cite = f"《{result['law']}》{result['heading']}"
    source = f"[官方原文]({result['url']})"
    if kind == "insufficient_input":
        return f"{cite}：请提供包含字词或数字的待核正文。{source}"
    if kind == "archived_only":
        historic = result["matched_history"]["historical_paragraph"]
        amendment = result["matched_history"]["amendment"]
        return (f"**仅匹配已废止的原第{historic['paragraph']}款。** {cite}该款自 {historic['effective_from']} 施行，"
                f"自 {historic['effective_until_exclusive']} 起废止。\n\n历史原文：“{historic['text']}”\n\n"
                f"现行快照收录的正文：“{result['text']}”\n\n{source} · "
                f"[废止依据：《{amendment['law']}》第{amendment['article']}条]({amendment['url']})")
    labels = {"full_article": "整条正文一致", "excerpt": "匹配连续节选", "no_match": "与指定条文不匹配"}
    lines = [f"**{labels[kind]}。** {cite}"]
    if kind == "no_match":
        correction = _single_substitution("".join(quote.split()), "".join(result["text"].split()))
        if correction:
            passage, pos, supplied, actual = correction
            lines.append(f"与最接近的等长原文相比，仅第 {pos + 1} 个非空白字符不同：引文为“{supplied}”，原文为“{actual}”。对应原文：“{passage}”")
    lines.extend([f"该条正文：“{result['text']}”", f"{source} · 本库核对日期 {result['retrieved']}"])
    return "\n\n".join(lines)


def search_index(query: str, count: int, target_index: str) -> list[dict]:
    res = requests.post(
        f"{api_base}/indices/search/hybrid",
        json={"query": query[:600], "top_k": count, "index_names": [target_index],
              "weight_accurate": 0.45}, timeout=35,
    )
    res.raise_for_status()
    return res.json()["results"]


@mcp.tool
def search_statutes(query: str, top_k: int = 5) -> list[dict]:
    """在中国大陆法条库精确定位指定条号，或用争点与法律术语混合检索。候选条文含官方出处，结合案情核验原文。"""
    query = query.strip()
    if not query:
        return []
    direct, expanded = plan_query(query)
    record = records.get(direct) if direct else unique_passage(query)
    if direct and record is None:
        return []
    if record is not None:
        law = record["law"]
        return [{"citation": f"《{law}》{record['heading']}", "text": record["text"],
                 **version_record(record)}]

    limit = max(1, min(top_k, 8))
    candidates = {}
    scores = {}
    terms = [query]
    if expanded and expanded != query:
        terms.append(expanded)
    for term in terms:
        hits = search_index(term, max(12, limit) if len(terms) > 1 else limit, index)
        seen = set()
        for rank, hit in enumerate(hits, start=1):
            key = (hit["path_or_url"], hit["title"])
            if key in seen:
                continue
            seen.add(key)
            candidates[key] = hit
            # Discount lower ranks while giving agreement between queries extra weight.
            scores[key] = scores.get(key, 0) + 1 / (rank + 2)
    result = []
    for key in sorted(scores, key=scores.get, reverse=True)[:limit]:
        hit = candidates[key]
        result.append({"citation": hit["title"], "text": hit["content"],
                       "url": hit["path_or_url"], "retrieved": hit.get("date", "")})
    return result


@mcp.tool
def search_labor_cases(query: str, top_k: int = 3) -> list[dict]:
    """仅检索最高法发布的劳动争议案例卡。结果是候选，须比较争点、事实和程序；无相似项时应说明。官网未披露的案号不得推断。"""
    query = query.strip()
    if not query:
        return []
    if not case_index:
        raise RuntimeError("案例索引尚未配置，请先运行案例导入并重启本服务。")
    limit = max(1, min(top_k, 8))
    hits = search_index(query, limit, case_index)
    results = []
    for hit in hits:
        card = case_by_title.get(hit["title"])
        if card and hit["path_or_url"] == card["url"]:
            results.append({key: card[key] for key in (
                "title", "case_name", "case_type", "source_locator", "case_numbers",
                "published", "decision_body", "url", "facts", "evidence", "holding", "limits")})
    return results


register_form(mcp, _quote_card)


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8091)
