# -*- coding: utf-8 -*-
"""工具 12：search_official_docs —— 官方资料检索与三级降级兜底（纯只读）。

三级降级（规范 4.5）：
- L1_LOCAL      在本地 knowledge/processed/（RM0433 63 章 + PM0253 5 章切分
                Markdown）做关键词检索。轻量文本匹配/打分，与项目其余部分
                同风格，不做向量检索。
- L2_WEB_OFFICIAL  L1 未命中且 allow_web_fallback=true 且芯片型号在"已验证
                清单"内：本工具绝不发起网络请求（MCP 运行环境可能无网络，
                也超出本项目当前阶段工具设计范围），只返回建议查询的官方
                域名范围与已核实的入口 URL，实际网络检索由上层客户端自行发起。
- L3_DOWNLOAD_GUIDE 其余情况（allow_web_fallback=false，或型号未知/未提供）：
                已验证型号返回推荐手册编号（RM0433/PM0253）、已核实下载 URL
                与本地导入路径指引；型号未知时明确提示"型号未知，无法给出
                已验证链接"，绝不编造任何"看起来像手册链接"的 URL——只给
                官方站点顶级域名。

红线：本模块中所有文档级 URL 均为人工核实过的入口（RM0433/PM0253 两个 PDF
直链已于 2026-11-28 实际下载验证，见 README"可用的官方入口"），清单之外
一律不提供文档直链。chip_model 匹配按前缀（如 STM32H743VITx → STM32H743）。
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.profile_store import Profile, ProfileError, load_profile

# MCP 服务端项目根（doc_fallback.py 位于 <根>/mcp_server/tools/ 下）；
# knowledge/ 属服务端资产（规范第二章目录骨架），相对路径基准在此。
SERVER_ROOT = Path(__file__).resolve().parents[2]

L1_LOCAL = "L1_LOCAL"
L2_WEB_OFFICIAL = "L2_WEB_OFFICIAL"
L3_DOWNLOAD_GUIDE = "L3_DOWNLOAD_GUIDE"

# 单文件读取上限（防异常巨型文件拖垮检索）；超出跳过并在 notes 说明
_MAX_FILE_BYTES = 8 * 1024 * 1024
# 单 token 单文件命中计数上限（长文档常见词防刷分）
_MAX_TOKEN_COUNT = 100
_DEFAULT_MAX_HITS = 5
_MAX_HITS_LIMIT = 20
# 命中片段展示长度
_SNIPPET_MAX_CHARS = 240

# 建议查询的官方域名范围（域名级，非文档直链，任何型号都可用）
SUGGESTED_DOMAINS = ("st.com", "developer.arm.com", "keil.com")

# ---- 已验证清单（目前仅 STM32H743 一个型号；新增型号必须先人工核实 URL）----
_VERIFIED_MANUALS: dict[str, dict] = {
    "STM32H743": {
        # README"可用的官方入口"已核实的型号产品页
        "product_page": "https://www.st.com/en/microcontrollers-microprocessors/stm32h743.html",
        "manuals": [
            {
                "manual_id": "RM0433",
                "title": "STM32H742/743/753 与 STM32H750 参考手册（寄存器级）",
                # 2026-11-28 人工核实可用并已成功下载（knowledge/raw/ 有原件）
                "verified_url": ("https://www.st.com/resource/en/reference_manual/"
                                 "rm0433-stm32h742-stm32h743753-and-stm32h750-"
                                 "value-line-advanced-armbased-32bit-mcus-"
                                 "stmicroelectronics.pdf"),
                "raw_filename": ("rm0433-stm32h742-stm32h743753-and-stm32h750-"
                                 "value-line-advanced-armbased-32bit-mcus-"
                                 "stmicroelectronics.pdf"),
            },
            {
                "manual_id": "PM0253",
                "title": "STM32F7/H7 Cortex-M7 编程手册（内核指令与调试）",
                # 2026-11-28 人工核实可用并已成功下载（knowledge/raw/ 有原件）
                "verified_url": ("https://www.st.com/resource/en/programming_manual/"
                                 "pm0253-stm32f7-series-and-stm32h7-series-"
                                 "cortexm7-processor-programming-manual-"
                                 "stmicroelectronics.pdf"),
                "raw_filename": ("pm0253-stm32f7-series-and-stm32h7-series-"
                                 "cortexm7-processor-programming-manual-"
                                 "stmicroelectronics.pdf"),
            },
        ],
    },
}

# 查询词分词：英文/数字/下划线词元 + 连续中文段（轻量规则，与项目风格一致）
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _match_known_chip(chip_model: str | None) -> str | None:
    """按前缀匹配已验证清单，返回清单键（如 STM32H743）或 None。"""
    if not isinstance(chip_model, str) or not chip_model.strip():
        return None
    chip_u = chip_model.strip().upper()
    for key in _VERIFIED_MANUALS:
        if chip_u.startswith(key.upper()):
            return key
    return None


def _load_profile_graceful(
    project_root: str | None, profile_path: str | None
) -> tuple[Profile | None, list[str]]:
    """宽松加载 profile：文档工具不因配置缺失而整体失败，降级并在 notes 说明。"""
    if not project_root:
        return None, ["未提供 project_root，chip_model 需显式传入，"
                      "knowledge_index 配置不可用"]
    try:
        return load_profile(project_root, profile_path), []
    except ProfileError as e:
        return None, [f"工程画像未加载（{e.code}）：{e.message}"]


def _resolve_knowledge_dir(knowledge_dir: str | None, profile: Profile | None) -> Path:
    """解析本地知识库目录：显式参数 > profile 的 knowledge_index.local_docs_dir
    （相对路径基准为服务端项目根，knowledge 属服务端资产）> 服务端默认路径。"""
    if knowledge_dir:
        return Path(knowledge_dir)
    if profile is not None:
        rel = (profile.raw.get("knowledge_index") or {}).get("local_docs_dir")
        if rel:
            p = Path(str(rel))
            return p if p.is_absolute() else SERVER_ROOT / p
    return SERVER_ROOT / "knowledge" / "processed"


def _search_local(
    knowledge_dir: Path, tokens: list[str], max_hits: int
) -> tuple[list[dict], list[str], int]:
    """对 knowledge_dir 下全部 .md 做关键词打分检索，返回 (行级命中, notes, 文件数)。

    打分：文件级 = 各 token 命中次数（封顶）之和 + 全部 token 命中的文件加权；
    行级排序 = 命中 token 种类数 → 所在文件得分 → 行号。命中片段附最近的上层
    Markdown 标题作上下文。纯文本匹配，无向量检索。
    """
    notes: list[str] = []
    if not knowledge_dir.is_dir():
        return [], [f"本地知识库目录不存在: {knowledge_dir}"], 0
    md_files = sorted(knowledge_dir.glob("*.md"))
    scored: list[tuple[int, int, str, list[str]]] = []
    for f in md_files:
        try:
            if f.stat().st_size > _MAX_FILE_BYTES:
                notes.append(f"文件过大跳过检索（>{_MAX_FILE_BYTES // (1024 * 1024)}MB）: {f.name}")
                continue
            text = f.read_bytes().decode("utf-8", errors="replace")
        except OSError as e:
            notes.append(f"读取失败跳过: {f.name}（{e}）")
            continue
        low = text.lower()
        present = {t: min(low.count(t), _MAX_TOKEN_COUNT) for t in tokens if low.count(t) > 0}
        if not present:
            continue
        distinct = len(present)
        score = sum(present.values()) + distinct * 10  # 全 token 命中的文件加权靠前
        scored.append((distinct, score, f.name, text.splitlines()))

    hits: list[dict] = []
    for file_distinct, file_score, fname, lines in sorted(
            scored, key=lambda x: (-x[0], -x[1], x[2])):
        heading = ""
        for i, line in enumerate(lines, start=1):
            low_line = line.lower()
            matched = [t for t in tokens if t in low_line]
            if not matched:
                if line.startswith("#"):
                    heading = line.lstrip("#").strip()
                continue
            hits.append({
                "source_file": fname,
                "line_no": i,
                "heading": heading,
                "text": line.strip()[:_SNIPPET_MAX_CHARS],
                "matched_terms": matched,
                "matched_term_count": len(matched),
                "file_score": file_score,
            })
    # 全局排序：命中 token 种类多 → 文件得分高 → 行号靠前；同名文件保持稳定
    hits.sort(key=lambda h: (-h["matched_term_count"], -h["file_score"],
                             h["source_file"], h["line_no"]))
    for h in hits[:max_hits]:
        h.pop("file_score", None)
    return hits[:max_hits], notes, len(md_files)


def _manual_entries(known_key: str | None, knowledge_dir: Path) -> list[dict]:
    """已验证手册条目（含本地 knowledge/raw 是否已有原件的状态标注）。"""
    if known_key is None:
        return []
    raw_dir = knowledge_dir.parent / "raw"
    out: list[dict] = []
    for m in _VERIFIED_MANUALS[known_key]["manuals"]:
        local = raw_dir / m["raw_filename"]
        out.append({
            "manual_id": m["manual_id"],
            "title": m["title"],
            "verified_url": m["verified_url"],
            "local_status": ("本地已有原件（knowledge/raw/）" if local.is_file()
                             else "本地未见原件"),
            "raw_filename": m["raw_filename"],
        })
    return out


def _import_guide(knowledge_dir: Path) -> dict:
    """本地导入路径指引（L3：把下载的官方手册导入本地知识库的固定流程）。"""
    return {
        "raw_dir": (knowledge_dir.parent / "raw").as_posix(),
        "processed_dir": knowledge_dir.as_posix(),
        "raw_dir_note": "原始官方 PDF 下载后放此处（文件名保持官方原名）",
        "processed_dir_note": "按章节切分后的 Markdown 放此处（供 L1 检索命中）",
        "naming_convention": "<手册编号>_<两位章节号>_<章节标题>.md（如 RM0433_15_DMA.md）",
        "split_tool": "tools/pdf_split/（项目自带切分脚本）",
    }


def search_official_docs(
    query: str,
    chip_model: str | None = None,
    allow_web_fallback: bool = True,
    project_root: str | None = None,
    profile_path: str | None = None,
    knowledge_dir: str | None = None,
    max_hits: int = _DEFAULT_MAX_HITS,
) -> dict:
    """官方资料检索：L1 本地知识库 → L2 官方域名建议 → L3 下载导入指引。

    输入：
      query               检索关键词（如 "DMA"、"Encoder interface mode"）；
      chip_model          可选；未传时取工程画像 project.chip_model；
      allow_web_fallback  默认 true；false 时 L1 未命中直接降级 L3；
      project_root        可选，用于读取工程画像（chip_model 默认值、
                          knowledge_index 官方入口配置）；缺失不报错，
                          降级并在 notes 说明；
      knowledge_dir       可选，显式指定本地知识库目录（测试/自定义布局用），
                          默认按 profile 配置或服务端 knowledge/processed；
      max_hits            L1 返回的命中片段条数上限（默认 5，最大 20）。

    红线：本工具不发起任何网络请求；L2/L3 只返回已人工核实的入口与直链，
    型号未知时明确提示且绝不编造链接。
    """
    if not isinstance(query, str) or not query.strip():
        return _err("INVALID_QUERY", "query 不能为空")
    query = query.strip()
    if not isinstance(max_hits, int) or isinstance(max_hits, bool) \
            or not 1 <= max_hits <= _MAX_HITS_LIMIT:
        return _err("INVALID_MAX_HITS",
                    f"max_hits 必须是 1~{_MAX_HITS_LIMIT} 的整数，收到 {max_hits!r}")

    notes: list[str] = []
    profile, pnotes = _load_profile_graceful(project_root, profile_path)
    notes.extend(pnotes)

    # chip_model：显式参数优先，否则取画像（画像也没有则留空）
    chip = chip_model if isinstance(chip_model, str) and chip_model.strip() else None
    if chip is None:
        chip = profile.chip_model if profile is not None else None
        if chip is None:
            notes.append("未提供 chip_model 且画像中无 chip_model，按型号未知降级")
    known_key = _match_known_chip(chip)

    kdir = _resolve_knowledge_dir(knowledge_dir, profile)
    tokens = [t.lower() for t in _TOKEN_RE.findall(query)]
    tokens = list(dict.fromkeys(tokens))  # 去重保序
    hits: list[dict] = []
    if not tokens:
        notes.append("查询词未解析出可检索关键词（英文/数字/中文词条），跳过 L1")
    else:
        hits, l1_notes, files_searched = _search_local(kdir, tokens, max_hits)
        notes.extend(l1_notes)

    if hits:
        return {
            "ok": True,
            "level_used": L1_LOCAL,
            "query": query,
            "chip_model": chip,
            "knowledge_dir": str(kdir),
            "files_searched": files_searched,
            "hit_count": len(hits),
            "hits": hits,
            "notes": notes,
        }

    # L1 未命中 → 降级。已验证型号 + 允许网络兜底 → L2（只给域名范围与
    # 已核实入口，不发起请求）；其余一律 L3（含型号未知：不编造任何链接）。
    manuals = _manual_entries(known_key, kdir)
    portals: dict[str, str] = {}
    if known_key is not None:
        portals["product_page"] = _VERIFIED_MANUALS[known_key]["product_page"]
    if profile is not None:
        configured = (profile.raw.get("knowledge_index") or {}).get(
            "official_portal_urls") or {}
        portals.update({str(k): str(v) for k, v in configured.items()})

    if allow_web_fallback and known_key is not None:
        level = L2_WEB_OFFICIAL
        notes.append("本工具不执行实际网络请求，仅给出受限域名范围建议，"
                     "实际网络检索需要上层客户端自行发起")
        notes.append("以下 URL 为已人工核实的官方入口（RM0433/PM0253 直链已于 "
                     "2026-11-28 实际下载验证）；清单之外的文档直链一律不提供")
    else:
        level = L3_DOWNLOAD_GUIDE
        if known_key is None:
            notes.append(f"芯片型号未知或未提供（{chip!r}），不在已验证清单内，"
                         "无法给出已验证的手册链接；以下仅为官方站点域名，"
                         "不是文档直链，绝不编造链接")
        else:
            notes.append("allow_web_fallback=false，跳过 L2，直接给出本地下载"
                         "与导入指引（全部 URL 已人工核实）")

    return {
        "ok": True,
        "level_used": level,
        "query": query,
        "chip_model": chip,
        "chip_known": known_key is not None,
        "knowledge_dir": str(kdir),
        "suggested_domains": list(SUGGESTED_DOMAINS),
        "recommended_manuals": manuals,
        "official_portal_urls": portals,
        "import_guide": _import_guide(kdir),
        "notes": notes,
    }


SEARCH_DOCS_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "检索关键词，如 'DMA'、"
                  "'Encoder interface mode'"},
        "chip_model": {"type": "string",
                       "description": "可选：芯片型号（如 STM32H743VITx）；"
                                      "默认取工程画像 project.chip_model"},
        "allow_web_fallback": {"type": "boolean", "default": True,
                               "description": "L1 未命中时是否给出官方网络检索"
                                              "建议（本工具永不实际联网）"},
        "project_root": {"type": "string",
                         "description": "可选：工程根路径，用于读取画像中的 "
                                        "chip_model 默认值与官方入口配置"},
        "profile_path": {"type": "string",
                         "description": "可选：.stm32_copilot.yaml 显式位置"},
        "knowledge_dir": {"type": "string",
                          "description": "可选：显式指定本地知识库目录"
                                         "（默认 knowledge/processed）"},
        "max_hits": {"type": "integer", "minimum": 1, "maximum": 20,
                     "default": 5, "description": "L1 命中片段条数上限"},
    },
    "required": ["query"],
}

SEARCH_DOCS_DESCRIPTION = (
    "官方资料三级降级检索：L1 在本地 knowledge/processed（RM0433/PM0253 章节"
    "切分 Markdown）做关键词检索并返回命中片段与来源位置；L1 未命中降级 L2，"
    "返回建议查询的官方域名范围与已核实入口（本工具绝不实际联网，检索由上层"
    "客户端自行发起）；仍不满足或 allow_web_fallback=false 时降级 L3，返回已"
    "验证手册编号（如 RM0433/PM0253）、已核实下载 URL 与本地导入路径指引。"
    "型号未知时明确提示且绝不编造文档链接。"
)
