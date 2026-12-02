# -*- coding: utf-8 -*-
"""编码与换行符检测保真模块。

职责：
- 真实探测文件编码（BOM / 严格试解码），国内 Keil 工程混用 GBK 与 UTF-8 很常见；
- 检测换行符 CRLF / LF / CR / MIXED / NONE；
- 按编辑器视角切分行（保证真实行号），行号从 1 开始；
- 字节级检测 "/* USER CODE BEGIN" 标记（ASCII 序列，与编码无关）；
- 计算文件原始字节的 SHA-256。

本模块只读，不做任何写操作。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# USER CODE 标记按原始字节匹配：该序列是纯 ASCII，GBK / UTF-8 下字节相同，
# 因此无需先成功解码即可判定，避免因编码误判导致漏检。
USER_CODE_MARKER_BYTES = b"/* USER CODE BEGIN"

# 仅按真实换行符切分，不用 str.splitlines()——后者会把 \v \f \x1c \x85 \u2028 等
# 也当作行边界，导致行号与编辑器显示错位。
_NEWLINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def detect_encoding(raw: bytes) -> str:
    """探测字节串的编码，返回编码名（可直接用于 decode）。

    判定顺序：BOM → 严格 UTF-8 → 严格 GBK → 严格 GB18030 → binary。
    纯 ASCII 会被 UTF-8 分支命中（ASCII 是 UTF-8 子集，二者行文一致）。
    空内容视为 utf-8。
    """
    if not raw:
        return "utf-8"
    # BOM 探测
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return "utf-32-le"
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32-be"
    if raw.startswith(b"\xff\xfe"):
        return "utf-16-le"
    if raw.startswith(b"\xfe\xff"):
        return "utf-16-be"
    # 严格试解码：任一失败即排除该编码
    try:
        raw.decode("utf-8", errors="strict")
        return "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        raw.decode("gbk", errors="strict")
        return "gbk"
    except UnicodeDecodeError:
        pass
    try:
        raw.decode("gb18030", errors="strict")
        return "gb18030"
    except UnicodeDecodeError:
        pass
    return "binary"


def decode_with(raw: bytes, encoding: str) -> str:
    """按探测到的编码解码为文本；binary 返回空串（调用方应先判编码）。

    encoding 未知时退化为 utf-8 + replace，保证不抛异常。
    """
    if encoding == "binary":
        return ""
    try:
        return raw.decode(encoding, errors="strict")
    except (UnicodeDecodeError, LookupError):
        return raw.decode("utf-8", errors="replace")


def detect_newline(text: str) -> str:
    """检测文本换行符风格：CRLF / LF / CR / MIXED / NONE。

    真实工程存在 CRLF 与 LF 混排（如本工程 main.c），混合时报 MIXED。
    """
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf          # 不计 CRLF 中的 \n
    cr = text.count("\r") - crlf          # 不计 CRLF 中的 \r
    kinds = [k for k, v in (("CRLF", crlf), ("LF", lf), ("CR", cr)) if v > 0]
    if not kinds:
        return "NONE"
    if len(kinds) > 1:
        return "MIXED"
    return kinds[0]


def split_source_lines(text: str) -> list[str]:
    """按 CRLF / LF / CR 切分为行列表，与文本编辑器显示的行一致。

    约定：以换行符结尾的文件，最后一个换行符不产生额外空行；
    空字符串返回 0 行。返回列表的第 i 个元素即第 i+1 行内容。
    """
    if text == "":
        return []
    parts = _NEWLINE_SPLIT_RE.split(text)
    if parts and parts[-1] == "" and text.endswith(("\r\n", "\r", "\n")):
        # 文本以换行符结尾：split 会在尾部多出一个空串，去掉
        parts.pop()
    return parts


def has_user_code_marker(raw: bytes) -> bool:
    """按原始字节判断是否含 "/* USER CODE BEGIN" 标记（与编码无关）。"""
    return USER_CODE_MARKER_BYTES in raw


def sha256_bytes(raw: bytes) -> str:
    """对原始字节计算 SHA-256（十六进制小写）。"""
    return hashlib.sha256(raw).hexdigest()


def read_source_segment(
    path: str | Path,
    start_line: int,
    end_line: int | None,
) -> dict:
    """读取文件 [start_line, end_line] 行区间（1 起始，闭区间），返回保真信息。

    返回字段：
      encoding / newline / total_lines / lines（[{line_no, text}]）/
      returned_range / truncated / has_user_code_marker / sha256 / warnings

    拒绝 / 异常情形抛 ValueError，由调用方（工具层）转换为结构化错误。
    本函数只读文件，不改任何内容。
    """
    p = Path(path)
    raw = p.read_bytes()

    encoding = detect_encoding(raw)
    if encoding == "binary":
        raise ValueError("文件不是文本（探测为 binary），拒绝按源码读取")
    text = decode_with(raw, encoding)
    newline = detect_newline(text)
    all_lines = split_source_lines(text)
    total = len(all_lines)

    if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
        raise ValueError(f"start_line 必须为 >= 1 的整数，收到 {start_line!r}")
    if end_line is None:
        end_line = total
    if not isinstance(end_line, int) or isinstance(end_line, bool) or end_line < 1:
        raise ValueError(f"end_line 必须为 >= 1 的整数或 None，收到 {end_line!r}")
    # start 越界优先于 start/end 顺序检查：越界是"空结果"语义，不是参数错误
    if start_line > total:
        return {
            "encoding": encoding,
            "newline": newline,
            "total_lines": total,
            "lines": [],
            "returned_range": None,
            "truncated": False,
            "has_user_code_marker": has_user_code_marker(raw),
            "sha256": sha256_bytes(raw),
            "warnings": [
                f"start_line({start_line}) 超出文件总行数({total})，返回空内容"
            ],
        }
    if start_line > end_line:
        raise ValueError(f"start_line({start_line}) 不能大于 end_line({end_line})")

    warnings: list[str] = []
    truncated = False
    real_end = min(end_line, total)
    if real_end < end_line:
        truncated = True
        warnings.append(f"end_line({end_line}) 超出文件总行数({total})，已截断至 {total}")

    seg = all_lines[start_line - 1 : real_end]
    lines = [{"line_no": start_line + i, "text": t} for i, t in enumerate(seg)]

    return {
        "encoding": encoding,
        "newline": newline,
        "total_lines": total,
        "lines": lines,
        "returned_range": [start_line, real_end],
        "truncated": truncated,
        "has_user_code_marker": has_user_code_marker(raw),
        "sha256": sha256_bytes(raw),
        "warnings": warnings,
    }
