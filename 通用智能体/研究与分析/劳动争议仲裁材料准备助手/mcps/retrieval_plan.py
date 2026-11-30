"""Recognize explicit citations and add neutral statutory search vocabulary."""
import re
import unicodedata


_LAWS = (
    "民法典", "劳动合同法", "劳动争议调解仲裁法", "消费者权益保护法实施条例",
    "消费者权益保护法", "电子商务法",
)
_LAW_ALIASES = {name: name for name in _LAWS}
for numeral in ("一", "二"):
    name = f"最高人民法院关于审理劳动争议案件适用法律问题的解释（{numeral}）"
    for prefix in ("最高人民法院关于审理劳动争议案件适用法律问题的解释",
                   "关于审理劳动争议案件适用法律问题的解释", "劳动争议司法解释", "劳动争议解释"):
        for suffix in (f"({numeral})", numeral):
            _LAW_ALIASES[prefix + suffix] = name
_NAME = "(?:" + "|".join(re.escape(alias) for alias in sorted(_LAW_ALIASES, key=len, reverse=True)) + ")"


def law_key(law: str) -> str:
    title = unicodedata.normalize("NFKC", law).strip().removeprefix("《").removesuffix("》").strip()
    title = title.removeprefix("中华人民共和国")
    return _LAW_ALIASES.get(title, title)

_TITLE = r"(?:中华人民共和国)?" + _NAME
_NUM = r"[0-9零一二三四五六七八九十百千]+"
_ARTICLE = r"第\s*" + _NUM + r"\s*条"
# Bare titles require a boundary or an explicit request verb. This avoids
# interpreting e.g. 德国民法典 as a citation to the mainland Civil Code.
_CITATION = re.compile(
    r"(?:《\s*(?P<quoted>" + _TITLE + r")\s*》|"
    r"(?:(?<![\w])|请核对|请查阅|请查|查询|根据|依据|依照|按照|参见|适用)"
    r"(?P<bare>" + _TITLE + r"))\s*第\s*(?P<number>" + _NUM + r")\s*条"
)
_DIGITS = "零一二三四五六七八九"
_UNITS = (("千", 1000), ("百", 100), ("十", 10), ("", 1))


def _canonical_number(n: int) -> str:
    parts = []
    for symbol, unit in _UNITS:
        d, n = divmod(n, unit)
        if d:
            if not (unit == 10 and d == 1 and not parts):
                parts.append(_DIGITS[d])
            parts.append(symbol)
        elif parts and n and parts[-1] != "零":
            parts.append("零")
    return "".join(parts)


def _article_number(token: str) -> int | None:
    if re.fullmatch(r"[1-9][0-9]{0,3}", token):
        return int(token)
    if not re.fullmatch(r"[一二三四五六七八九十][零一二三四五六七八九十百千]{0,8}", token):
        return None
    n = digit = 0
    for c in token:
        if c in _DIGITS:
            digit = _DIGITS.index(c)
        else:
            n += (digit or 1) * {"千": 1000, "百": 100, "十": 10}[c]
            digit = 0
    n += digit
    return n if 0 < n < 10_000 and _canonical_number(n) == token else None


# Each entry requires a subject AND one of its associated dispute cues.
# These phrases are retrieval vocabulary, independent of article numbers.
_ISSUES = (
    (r"解雇|辞退|开除|解除|降薪|减薪", r"举证|证据|谁证明|谁来证明",
     "用人单位作出 解除劳动合同 减少劳动报酬 用人单位负举证责任"),
    (r"社保|社会保险", r"不缴|不交|放弃|现金|补助|补贴",
     "用人单位与劳动者约定 无需缴纳社会保险费 经济补偿"),

    (r"房东|新房主|租客|承租人|租赁物", r"卖房|卖掉|卖了|出售|易主|换房东|新房主|所有权变动",
     "租赁物在承租人按照租赁合同占有期限内发生所有权变动 租赁合同的效力"),
    (r"老客|老用户|新客|同一商品|同款|会员|杀熟", r"杀熟|涨价|更贵|差价|不一样|不同价|贵|价格",
     "消费者不知情时 经营者 同等交易条件 不同价格"),
    (r"网购|网上买|网上下单|快递|定做|定作|定制", r"反悔|退货|不想要|七天无理由|七日无理由",
     "经营者采用网络方式销售商品 消费者七日内退货 无需说明理由 除外情形"),
    (r"工资|薪水|劳动报酬", r"欠薪|拖欠|欠着|一直没发|仲裁时效",
     "劳动关系存续期间 拖欠劳动报酬 劳动争议 申请仲裁 时效"),
)


def plan_query(query: str) -> tuple[tuple[str, int] | None, str]:
    """Return one unambiguous citation and an optional supplementary query."""
    text = unicodedata.normalize("NFKC", query).strip()
    direct = None
    refs = list(_CITATION.finditer(text))
    if len(refs) == 1 and len(re.findall(_ARTICLE, text)) == 1:
        ref = refs[0]
        # An inserted article, range, or list needs separate treatment.
        tail = text[ref.end():].lstrip()
        number = _article_number(ref["number"])
        foreign_title = re.search(r"(?:德国|法国|日本|韩国|台湾|香港|澳门)(?:地区|的)?\s*$", text[:ref.start()])
        not_single = re.match(r"^(?:之[一二三四五六七八九十]|[至到~～—-]\s*第?\s*[0-9一二三四五六七八九十])", tail)
        if number and not foreign_title and not not_single:
            law = law_key(ref["quoted"] or ref["bare"])
            direct = (law, number)
    terms = [phrase for subject, cue, phrase in _ISSUES
             if re.search(subject, text) and re.search(cue, text)]
    if terms and re.search(r"定做|定制|定作|按.{0,5}尺寸", text) and any("退货" in p for p in terms):
        terms.append("消费者定作的商品")
    return direct, " ".join(terms)
