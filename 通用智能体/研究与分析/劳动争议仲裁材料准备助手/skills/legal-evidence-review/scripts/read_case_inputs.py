"""Read UTF-8 evidence from this turn's Nexent inputs without creating artifacts."""
import json
import re
import sys
from pathlib import Path

# These are locations for human review, never findings about what happened.
ACTION_WORDS = {
    "签署": re.compile(r"签署|签字|签名|签章|签过|签了|签表|未签|没[有]?签"),
    "交回文件": re.compile(r"交回|交还|退回|寄回|回传|回寄|交表|提交.{0,10}(申请|表格)"),
    "联系或办理交接": re.compile(r"联系|交接|交给|办理离职"),
}

def action_mentions(files):
    result = {action: [] for action in ACTION_WORDS}
    for item in files:
        for line_no, line in enumerate(item.get("content", "").splitlines(), 1):
            for clause in re.split(r"[。！？；]", line):
                text = clause.strip()
                if not text:
                    continue
                for action, pattern in ACTION_WORDS.items():
                    if pattern.search(text) and len(result[action]) < 6:
                        result[action].append({"文件": item["file"], "行": line_no, "原文片段": text[:180]})
    return result

def read_inputs(names=(), seen=(), recheck=(), initial=False):
    cwd = Path.cwd()
    root = cwd.parent if cwd.name == "outputs" else cwd
    inputs = root / "inputs"
    if not inputs.is_dir():
        return {"files": [], "notice": "本轮未找到输入目录，请提供附件或粘贴摘录。"}
    files = []
    paths = [path for path in sorted(inputs.iterdir()) if not path.is_symlink() and path.is_file()]
    # Nexent stages attachments as inputs/{index:03d}_{filename}.
    by_upload = {}
    for path in paths:
        upload_name = re.sub(r"^[0-9]{3,}_", "", path.name, count=1)
        by_upload.setdefault(upload_name, []).append(path)
    if len(paths) > 1 and not (initial or names or seen or recheck):
        return {
            "files": [], "已登记未重读": [], "可选上传名": list(by_upload),
            "notice": "目录有多件，尚未打开正文。有旧目录请按上轮每个已读文件传 --seen=原始上传名 后重试。首次对话且没有任何旧目录时传 --initial。"
        }
    selected = set()
    missing = []
    for name in dict.fromkeys(names):
        matches = by_upload.get(name) or [path for path in paths if path.name == name]
        if not matches:
            missing.append(name)
        selected.update(matches)
    # A seen name only identifies the old document unambiguously when it is unique.
    # Keep all versions for comparison if a later upload has the same name.
    skipped = set()
    for name in set(seen) - set(recheck):
        matches = by_upload.get(name, [])
        if len(matches) == 1:
            skipped.update(matches)
    # Nexent provides a fresh outputs directory for each run. An empty directory
    # records completion without retaining evidence names, text or a downloadable file.
    outputs = root / "outputs"
    receipt = outputs / ".legal-evidence-text-complete"
    if receipt.is_dir():
        return {"files": [], "已登记未重读": [], "notice": "本轮所需正文已返回。直接使用前一次脚本结果和上一轮证据目录完成整理。"}
    for path in paths:
        if path in skipped or (names and path not in selected):
            continue
        item = {"file": path.name}
        if path.suffix.lower() not in {".txt", ".md", ".csv"}:
            item["notice"] = "此读取器仅处理文本，请提供可读的文字摘录。"
        elif path.stat().st_size > 65536:
            item["notice"] = "超过单文件 64 KiB，请按材料拆分或选取相关段落。"
        else:
            try:
                item["content"] = path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                item["notice"] = "文件编码无法读取，请以 UTF-8 保存或粘贴摘录。"
        files.append(item)
    accounted_for = {item["file"] for item in files if "content" in item}
    accounted_for.update(path.name for path in skipped)
    if outputs.is_dir() and paths and not missing and len(accounted_for) == len(paths):
        receipt.mkdir(exist_ok=True)
    return {
        "files": files,
        "正文读取说明": "files 中的 content 即已读到的完整文本。以此更新本轮；已登记未重读的文件沿用上轮目录。",
        "已登记未重读": sorted(path.name for path in skipped),
        "未找到的指定附件": missing,
        "当轮附件动作定位": action_mentions(files),
        "定位说明": "最多列每类前六个匹配片段，每个片段前180字；原文以files为准。要求交回是要求；签署、交回申请和办理其他交接是三个动作。无匹配只表示没有定位到。更新状态须有本会话用户原话或附件陈述，并注明是谁所述。"
    }


def source_card(excerpts):
    # Arguments are model-transcribed pointers, not authenticated user messages.
    # Keep them as quotations; a topic, instruction or question never changes a status.
    limit = 450
    quotes = [item[:limit] for item in excerpts[:5] if item.strip()]
    actions = ("签署离职申请", "交回离职申请")
    mentions = {action: [] for action in actions}
    for quote in quotes:
        for sentence in re.findall(r"[^。；！？!?\n]+[！？?]?", quote):
            sentence = sentence.strip()
            if not sentence or any(cue in sentence for cue in ("？", "?", "吗", "是否", "能否", "能写", "可不可以", "能不能", "请", "要求", "告知", "她说", "他说", "公司说", "HR说", "模板上写")):
                continue
            # Only index a first-person statement. Even a match must be checked against the original.
            for action, pat in zip(actions, (r"我(?:当时|本人|并|也|已经|还|没有|没|未|已|从未|并未|亲自|自己|确实|曾经|曾){0,6}签", r"我(?:当时|本人|并|也|已经|还|没有|没|未|已|从未|并未|亲自|自己|确实|曾经|曾){0,6}(?:交回|寄回|交还|回传)")):
                if re.search(pat, sentence):
                    mentions[action].append(sentence)
    return {
        "供逐字回查的用户消息摘句": quotes,
        "第一人称动作候选原句": mentions,
        "说明": "摘句由助手从本对话抄入，须对照原消息；不是新增证据。动作候选只定位原话，不识别法律效果。交回缺直接来源时固定用：交回情况待本人说明。待补问题直接问：这份申请后来怎么处理？不要假设答案。"
    }

if __name__ == "__main__":
    prefix = "--file="
    names = [arg[len(prefix):] for arg in sys.argv[1:] if arg.startswith(prefix)]
    seen = [arg.removeprefix("--seen=") for arg in sys.argv[1:] if arg.startswith("--seen=")]
    recheck = [arg.removeprefix("--recheck=") for arg in sys.argv[1:] if arg.startswith("--recheck=")]
    excerpts = [arg for arg in sys.argv[1:] if arg != "--initial" and not arg.startswith((prefix, "--seen=", "--recheck="))]
    result = read_inputs(names + recheck if names or recheck else (), seen, recheck, initial="--initial" in sys.argv[1:])
    result["口述定位卡"] = source_card(excerpts)
    print(json.dumps(result, ensure_ascii=False))
