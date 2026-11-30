"""Rebuild two article-level judicial-interpretation snapshots from the Supreme People's Court."""
import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup


BASE_NAME = "最高人民法院关于审理劳动争议案件适用法律问题的解释"
FIRST_URL = "https://www.court.gov.cn/zixun/xiangqing/282121.html"
SECOND_URL = "https://www.court.gov.cn/fabu/xiangqing/472691.html"
SOURCES = [
    ("一", "法释〔2020〕26号", "2021-01-01", 54, FIRST_URL),
    ("二", "法释〔2025〕12号", "2025-09-01", 21, SECOND_URL),
]
ARTICLE = re.compile(r"^(第[一二三四五六七八九十]+条)\s*(.+)$")
FIRST_END = "本解释自2021年1月1日起施行。"
SECOND_END = (
    "本解释自2025年9月1日起施行。《" + BASE_NAME + "（一）》（法释〔2020〕26号）"
    "第三十二条第一款同时废止。最高人民法院此前发布的司法解释与本解释不一致的，以本解释为准。"
)
REPEALED_START = "用人单位与其招用的已经依法享受养老保险待遇或者领取退休金的人员"
RETAINED_START = "企业停薪留职人员、未达到法定退休年龄的内退人员"


def heading(number):
    digits = "零一二三四五六七八九"
    if number < 10:
        numeral = digits[number]
    else:
        tens, ones = divmod(number, 10)
        numeral = (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")
    return "第" + numeral + "条"


def collect(source, retrieved):
    part, doc_no, effective, count, url = source
    law = BASE_NAME + f"（{part}）"
    response = requests.get(url, timeout=(8, 30))
    response.raise_for_status()
    soup = BeautifulSoup(response.content.decode("utf-8"), "html.parser")
    body = soup.select_one(".txt_txt")
    if body is None or law not in body.get_text() or doc_no not in body.get_text():
        raise ValueError(f"未找到司法解释正文与文号：{url}")
    full_text = body.get_text()
    for tag in body.find_all(["br", "p", "div"]):
        tag.insert_after("\n")
    lines = [line.strip() for line in body.get_text().splitlines() if line.strip()]
    records = []
    version = f"{doc_no}，{effective}施行"
    for line in lines:
        match = ARTICLE.match(line)
        if match:
            title, text = match.groups()
            number = len(records) + 1
            if title != heading(number):
                raise ValueError(f"{law}：{title} 与预期 {heading(number)} 不一致")
            records.append(dict(law=law, version=version, article=number, heading=title,
                                text=text, url=url, retrieved=retrieved, effective_from=effective))
        elif records:
            records[-1]["text"] += "\n" + line
        if len(records) == count:
            break
    expected_end = FIRST_END if part == "一" else SECOND_END
    if len(records) != count or records[-1]["text"] != expected_end:
        raise ValueError(f"{law}：请人工复核条数与施行条款")
    # Check the entire reconstructed sequence against the article container before markup handling.
    canonical = "".join("".join((row["heading"], row["text"])) for row in records)
    canonical = "".join(canonical.split())
    if canonical not in "".join(full_text.split()):
        raise ValueError(f"{law}：正文与官网分段不一致")
    return records, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd() / "judicial_snapshot")
    parser.add_argument("--check", action="store_true", help="compare all text and metadata apart from collection date")
    args = parser.parse_args()
    retrieved = date.today().isoformat()
    first, first_hash = collect(SOURCES[0], retrieved)
    second, second_hash = collect(SOURCES[1], retrieved)
    old = first[31]
    paragraphs = old["text"].split("\n")
    if len(paragraphs) != 2 or not paragraphs[0].startswith(REPEALED_START) or not paragraphs[1].startswith(RETAINED_START):
        raise ValueError("解释（一）第三十二条原文已变化，请复核两款的状态")
    repeal_note = "依解释（二）第二十一条，自2025-09-01起本条原第一款废止。此处仅展示原第二款。"
    history = dict(old, paragraph=1, text=paragraphs[0], status="已废止",
                   effective_until_exclusive="2025-09-01", status_source=SECOND_URL,
                   amendment_law=second[20]["law"], amendment_article=second[20]["article"])
    old.update(text=paragraphs[1], version=old["version"] + "；" + repeal_note,
               active_paragraphs=[2], status_note=repeal_note, status_source=SECOND_URL)
    files = {"articles.json": first + second, "repealed_history.json": [history]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        path = args.output_dir / name
        if args.check:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if [(r | {"retrieved": ""}) for r in existing] != [(r | {"retrieved": ""}) for r in rows]:
                raise ValueError(f"{name} 与最高法原文或效力标注不一致")
        else:
            write_json(path, rows)
    print(f"54+21 articles, 1 archived paragraph. Official text SHA-256: {first_hash}, {second_hash}")


if __name__ == "__main__":
    main()
