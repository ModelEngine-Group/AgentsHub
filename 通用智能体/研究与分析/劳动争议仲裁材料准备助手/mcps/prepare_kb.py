"""Prepare the separate statute and case knowledge bases, using the Compose helper."""
import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

STATE = Path("/state")
BASE = os.getenv("NEXENT_CONFIG_URL", "http://nexent-config:5010").rstrip("/")
NAMES = {"laws": "中国大陆法律条文库", "cases": "劳动争议典型案例库"}
V1_LAWS = {"民法典", "劳动合同法", "劳动争议调解仲裁法", "消费者权益保护法",
           "消费者权益保护法实施条例", "电子商务法"}
V1_SHA256 = "e64853eedb61ebaf35dda08ae26ee67beebf5885598c23a50a40fbe434c2879e"


def api(method, path, **kwargs):
    response = requests.request(method, BASE + path, timeout=(10, 180), **kwargs)
    response.raise_for_status()
    return response.json()


def make_documents(rows, corpus):
    docs = {}
    case_filenames = set()
    for row in rows:
        if corpus == "laws":
            title = f"《{row['law']}》{row['heading']}"
            content = title + "\n" + row["text"]
            if row.get("status_note"):
                content += "\n版本说明（编者注）：" + row["status_note"] + "\n效力依据：" + row["status_source"]
            filename = row["law"] + ".txt"
            date = row["retrieved"]
        else:
            title = row["title"]
            content = row["text"]
            filename = row["id"] + ".txt"
            if filename in case_filenames:
                raise ValueError(f"案例 ID 重复：{filename}")
            case_filenames.add(filename)
            date = row["published"]
        if title in docs or not row["text"].strip() or not row["url"].startswith("https://"):
            raise ValueError(f"数据异常：{title}")
        docs[title] = {
            "content": content, "filename": filename,
            "path_or_url": row["url"], "source_type": "url",
            "metadata": {"title": title, "languages": ["zh"], "date": date},
        }
    if not docs:
        raise ValueError("法条快照为空")
    return docs


def v1_titles(rows):
    previous = [row for row in rows if row["law"] in V1_LAWS]
    def title(row):
        return f"《{row['law']}》{row['heading']}"
    fields = ("law", "article", "heading", "text", "url", "retrieved")
    values = [[row[f] for f in fields] for row in sorted(previous, key=title)]
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(previous) != 1617 or len(rows) != 1692 or hashlib.sha256(payload).hexdigest() != V1_SHA256:
        raise ValueError("此升级仅适用于六部法条的 1,617 条旧快照及新增的 75 条解释")
    return {title(row) for row in previous}


def validate_existing(response, docs):
    """Return already-indexed titles only if each chunk exactly matches the snapshot."""
    rows = response["chunks"]
    if int(response["total"]) != len(rows):
        raise ValueError("目标库超出快照容量或分块清单不完整")
    seen = set()
    for chunk in rows:
        title = chunk["title"]
        expected = docs.get(title)
        if not expected or title in seen or chunk.get("date") != expected["metadata"]["date"] or any(
            chunk.get(field) != expected[field] for field in ("content", "filename", "path_or_url")
        ):
            raise ValueError(f"目标库含其他文本、来源或重复分块：{title}。请选择新的知识库名称。")
        seen.add(title)
    return seen


def read_existing(index, docs):
    result = api("POST", f"/indices/{quote(index, safe='')}/chunks",
                 params={"page": 1, "page_size": len(docs) + 1})
    return validate_existing(result, docs)


def write_json(filename, data):
    target = STATE / filename
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def prepare(args):
    corpus = args.corpus
    if args.upgrade_from_v1 and (corpus != "laws" or not args.index):
        raise ValueError("升级旧法条库需要 --corpus laws 和 --index 明确指定原索引")
    filename = "articles.json" if corpus == "laws" else "cases.json"
    checkpoint_name = "import.json" if corpus == "laws" else "case-import.json"
    index_name = "index.json" if corpus == "laws" else "case-index.json"
    name = args.name or NAMES[corpus]
    raw = Path(__file__).with_name(filename).read_bytes()
    rows = json.loads(raw)
    docs = make_documents(rows, corpus)
    signature = hashlib.sha256(raw).hexdigest()
    models = api("GET", "/model/list")["data"]
    embeddings = [m for m in models if m["model_type"] == "embedding"]
    if args.models:
        for m in embeddings:
            print(m["model_id"], m["display_name"], m.get("connect_status", ""))
        return
    if args.embedding_model_id not in [m["model_id"] for m in embeddings]:
        raise ValueError("请选择该实例可用的文本向量模型 ID（使用 --models 查看）")
    if args.dimension is None or args.dimension < 1:
        raise ValueError("请通过 --dimension 指定该向量模型实际输出的维度")
    checkpoint = STATE / checkpoint_name
    saved = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    inventory = api("GET", "/indices", params={"include_stats": True}).get("indices_info", [])
    matches = [i for i in inventory if (i["name"] == args.index if args.index else i["display_name"] == name)]
    if len(matches) > 1:
        raise ValueError("同名知识库不唯一；使用 --index 指定目标内部索引")
    if args.index and not matches:
        raise ValueError("指定的索引不存在或不可见")
    if matches:
        info = matches[0]
        if info.get("embedding_model_id") != args.embedding_model_id:
            raise ValueError("目标库使用其他向量模型，请选择新库名或正确的模型 ID")
        index = info["name"]
    elif not args.apply:
        print(f"预检通过：将创建 {name} 并导入 {len(docs)} 条。")
        return
    else:
        created = api("POST", "/indices/" + quote(name, safe=""),
                      params={"embedding_dim": args.dimension},
                      json={"embedding_model_id": args.embedding_model_id, "preserve_source_file": False})
        index = created["id"]
        saved = {"index": index, "source_sha256": signature, "base": BASE, "model": args.embedding_model_id}
        write_json(checkpoint_name, saved)

    seen = read_existing(index, docs)
    missing = [doc for title, doc in docs.items() if title not in seen]
    owned = (saved.get("index"), saved.get("source_sha256"), saved.get("base"), saved.get("model")) == (
        index, signature, BASE, args.embedding_model_id)
    if missing and owned and saved.get("mode") == "upgrade" and not v1_titles(rows).issubset(seen):
        raise ValueError("续传前发现一部分旧法条缺失，请先复核原库状态。")
    if missing and not owned:
        if not args.upgrade_from_v1 or seen != v1_titles(rows):
            raise ValueError("目标库不是完整旧快照或当前任务创建的库，请指定新库名。")
        if args.apply:
            write_json(checkpoint_name, {"index": index, "source_sha256": signature,
                                        "base": BASE, "model": args.embedding_model_id, "mode": "upgrade"})
    if not args.apply:
        print(f"预检通过：目标 {index}；已匹配 {len(seen)} 条，尚需导入 {len(missing)} 条。")
        return
    for offset in range(0, len(missing), 24):
        batch = missing[offset:offset + 24]
        response = api("POST", f"/indices/{quote(index, safe='')}/documents", json=batch)
        if not response.get("success") or response.get("total_indexed") != len(batch):
            raise RuntimeError("分块未全部写入；待索引可查后重跑本命令，将复核并续传")
        print(f"{min(offset + len(batch) + len(seen), len(docs))}/{len(docs)}", flush=True)
    for attempt in range(10):
        if len(read_existing(index, docs)) == len(docs):
            write_json(index_name, {"index": index})
            print(f"知识库就绪，已验证 {len(docs)} 条。请在 Nexent 知识库检索工具中选择 {index}。")
            return
        time.sleep(1)
    raise RuntimeError("检索端尚未确认完整快照；稍后重跑，旁路索引文件尚未更新")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--corpus", choices=NAMES, default="laws")
    parser.add_argument("--name", help="默认使用对应资料库名称")
    parser.add_argument("--index", help="已存在的目标内部索引，可替代按名称匹配")
    parser.add_argument("--upgrade-from-v1", action="store_true",
                        help="完整验证旧库的 1,617 条后在原索引补充 75 条司法解释")
    parser.add_argument("--embedding-model-id", type=int)
    parser.add_argument("--dimension", type=int)
    parser.add_argument("--apply", action="store_true", help="执行写入；省略时仅预检")
    args = parser.parse_args()
    if args.apply:
        STATE.mkdir(parents=True, exist_ok=True)
        with (STATE / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(args)
    else:
        prepare(args)
