# -*- coding: utf-8 -*-
"""工具 6 / 7 / 8：inspect_hardware_config、query_svd、calc_embedded_math（纯只读）。

inspect_hardware_config：.ioc 存在时忠实转录 CubeMX 的 KEY=VALUE 键值对
（外设前缀归类，含 \\: / \\# 等原始转义序列原样返回，不做时钟树二次推导）；
无 .ioc 时自动降级读取 .uvprojx 芯片宏、stm32*_conf.h / RTE_Components.h
启用模块宏与 main.c 外设初始化函数摘要。.ioc 属只读后缀（path_guard
黑名单），内部读取走 check_internal_read_path（"只读 ≠ 不可读"：越界
与目录黑名单照旧硬拦截，仅放行只读后缀条目）。

query_svd：解析 profile.svd_path 指向的 CMSIS-SVD 文件（标准库
xml.etree.ElementTree，不引入新依赖、不用正则啃 XML），三级递进查询
（外设 → 寄存器 → 位域），名称大小写不敏感，正确处理 <peripheral
derivedFrom="..."> 的寄存器组继承（派生外设无 <registers> 节点时沿
derivedFrom 链取祖先定义，防环）。地址全部整数运算后以十六进制字符串
呈现。匹配不到时返回 NOT_FOUND 类错误码并列出该层级实际存在的候选名。

calc_embedded_math：全部公式可查证（依据本地 RM0433 切分稿，
knowledge/processed/）——
- 定时器：实际频率 = CK_PSC / ((PSC+1) × (ARR+1))，RM0433 §38.3.1
  Time-base unit（update event = counter clock / (PSC+1) / (ARR+1)）；
  PSC 恒为 16 位（§38.3.1 分频因子 1~65536）；ARR 位宽随定时器：
  TIM1/TIM8 为 16 位（§38.4.14 ARR[15:0]），TIM2/TIM5 为 32 位
  （§39.3），其余基础定时器 16 位。PWM 占空比 = CCRx/(ARR+1)
  （§38.3.10，边沿对齐 PWM mode 1 向上计数）。
- USART：OVER8=0 时 Tx/Rx baud = usart_ker_ck_pres / USARTDIV，
  OVER8=1 时 baud = 2 × usart_ker_ck_pres / USARTDIV；BRR = USARTDIV
  （OVER8=0 整数直写；OVER8=1 按 §48.5.7 规则编码）；USARTDIV ≥ 16。
  （RM0433 §48.5.7 USART baud rate generation）
- 编码器：TI12 模式（SMS=011）在 TI1/TI2 的上升与下降沿均计数
  （RM0433 §38.3.22 Encoder interface mode），每转计数 = 4 × 编码器线数；
  转速 RPM = 计数增量 / (4 × PPR) / 采样时间 × 60。
- ADC：采样档位 1.5/2.5/8.5/16.5/32.5/64.5/387.5/810.5 个 ADC 时钟周期
  （RM0433 §25.4.13，SMP[2:0] 档位表）；总转换时间 TCONV = TSMPL + TSAR
  （§25.4.17；14 位 TSAR = 7.5 周期为手册原文，其余分辨率 TSAR 按
  器件 datasheet 惯例给出并在结果中注明来源与核实提示）。
"""

from __future__ import annotations

import fnmatch
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..adapters.keil_stm32 import KeilAdapter, walk_files
from ..core import path_guard
from ..core.encoding_utils import decode_with, detect_encoding
from ..core.profile_store import ProfileError, load_profile

# 输出上限保护（防异常巨型文件刷屏）
_MAX_MODULES = 100          # inspect_hardware_config 单次返回的外设前缀数
_MAX_REGISTERS = 200        # query_svd 单外设寄存器列表上限
_MAX_FIELDS = 100           # query_svd 单寄存器位域列表上限
_MAX_CANDIDATES = 20        # NOT_FOUND 错误里列出的候选名数量
_MAX_CONFIG_HEADERS = 10    # 降级路径收录的配置头文件数

# 降级路径关注的文件名：RTE_Components.h（Keil RTE）与 stm32*_conf.h（HAL 配置）
_CONF_HEADER_PATTERNS = ("rte_components.h", "stm32*conf*.h")

# "#define XXX_MODULE_ENABLED" 风格启用宏（HAL 配置头文件）
_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z0-9_]+)\b", re.MULTILINE)

# main.c 外设初始化函数（CubeMX 生成形如 MX_TIM1_Init）
_MX_INIT_RE = re.compile(r"\bMX_([A-Za-z0-9_]+)_Init\b")


def _err(code: str, reason: str, **extra) -> dict:
    out = {"ok": False, "error_code": code, "reason": reason}
    out.update(extra)
    return out


def _load_profile_or_error(project_root: str, profile_file: str | None):
    try:
        return load_profile(project_root, profile_file), None
    except ProfileError as e:
        return None, _err(e.code, e.message)


def _read_text_file(abs_path: Path) -> str | None:
    """按探测编码读取文本文件；失败返回 None（由调用方决定降级行为）。"""
    try:
        raw = abs_path.read_bytes()
    except OSError:
        return None
    enc = detect_encoding(raw)
    if enc == "binary":
        return None
    return decode_with(raw, enc)


# --------------------------------------------------------------------------
# 工具 6：inspect_hardware_config
# --------------------------------------------------------------------------

def _filter_match(module_name: str, module_filter: str) -> bool:
    """.ioc 场景的模块过滤：外设名大小写不敏感前缀匹配（"TIM" 命中 TIM1/TIM2...）。"""
    return module_name.casefold().startswith(module_filter.casefold())


def _substring_match(name: str, module_filter: str) -> bool:
    """降级场景的模块过滤：宏名/函数名大小写不敏感子串匹配
    （"TIM" 命中 HAL_TIM_MODULE_ENABLED、MX_TIM1_Init——这类名字带 HAL_/MX_ 前缀，
    前缀匹配不适用）。"""
    return module_filter.casefold() in name.casefold()


def _locate_ioc(root: Path, profile) -> tuple[str | None, Path | None, list[str]]:
    """定位 .ioc：配置 ioc_path 优先（人工确认的真相源），walk_files 兜底。

    两个入口都走 check_internal_read_path（越界 + 目录黑名单硬拦截，
    只读后缀 .ioc 放行读）。返回 (rel_path, abs_path, notes)。
    """
    notes: list[str] = []
    if profile.ioc_path:
        dec = path_guard.check_internal_read_path(str(root), profile.ioc_path, profile)
        if dec.allowed and Path(dec.abs_path).is_file():
            return dec.rel_path, Path(dec.abs_path), notes
        notes.append(f"配置 ioc_path={profile.ioc_path!r} 未命中工程内文件，改为目录探测")

    for f in walk_files(root, ".ioc", max_files=50):
        try:
            rel = os.path.relpath(str(f), str(root)).replace("\\", "/")
        except ValueError:
            continue  # 跨盘符等工程外文件不取
        if rel.startswith(".."):
            continue
        dec = path_guard.check_internal_read_path(str(root), rel, profile)
        if dec.allowed:
            notes.append("配置未提供 ioc_path，由目录探测定位")
            return dec.rel_path, Path(dec.abs_path), notes
    return None, None, notes


def _parse_ioc_modules(text: str) -> tuple[dict, int]:
    """.ioc 忠实转录：按行 "KEY=VALUE"，键按第一个 "." 切出外设前缀。

    值原样保留（含 CubeMX 的 \\: / \\# 转义序列，不还原不推导）；
    无 "." 的键与无 "=" 的行跳过并计数。
    返回 (modules: {外设前缀: {子键: 原值}}, skipped_count)。
    """
    modules: dict[str, dict[str, str]] = {}
    skipped = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, _, val = line.partition("=")
        prefix, sep, sub = key.strip().partition(".")
        if not sep or not sub:
            skipped += 1  # 无外设前缀的键，无法归类
            continue
        modules.setdefault(prefix, {})[sub] = val.strip()
    return modules, skipped


def _ioc_clocks(modules: dict) -> dict:
    """从转录结果中挑出 RCC 的频率键做数值化便利视图（仅转数值，不推导）。

    CubeMX 键名存在两种后缀风格（Freq_Value / Freq_VALUE），统一按
    小写比较收录。"""
    clocks: dict = {}
    for key, val in (modules.get("RCC") or {}).items():
        kl = key.lower()
        if kl.endswith("freq_value") or kl.endswith("freq"):
            try:
                clocks[key] = int(val)
            except ValueError:
                clocks[key] = val  # 非纯数值的键原样保留
    return clocks


def _hardware_from_ioc(root: Path, ioc_rel: str, ioc_abs: Path,
                       module_filter: str | None) -> dict:
    text = _read_text_file(ioc_abs)
    if text is None:
        return _err("IOC_READ_FAILED", f".ioc 存在但读取失败（编码探测为二进制或 IO 错误）: {ioc_rel}")
    modules_all, skipped = _parse_ioc_modules(text)

    mf = (module_filter or "").strip()
    if mf:
        modules = {p: kv for p, kv in modules_all.items() if _filter_match(p, mf)}
    else:
        modules = modules_all

    key_count = sum(len(kv) for kv in modules.values())
    module_items = list(modules.items())[:_MAX_MODULES]
    truncated = len(modules) > _MAX_MODULES

    out = {
        "ok": True,
        "project_root": str(root),
        "data_source": "ioc",
        "ioc_path": ioc_rel,
        "module_filter": mf or None,
        "modules": dict(module_items),
        "module_count": len(modules),
        "key_count": key_count,
        # 时钟便利视图始终取自全量 RCC 键（时钟是全局信息，不受 module_filter 影响）
        "clocks": _ioc_clocks(modules_all),
        "skipped_lines": skipped,
        "notes": [
            "键值对忠实转录自 .ioc，包含 CubeMX 原始转义序列（如 \\: ），"
            "不做语义还原与时钟树二次推导；外设前缀即 modules 字典键",
            "clocks 取自全量 RCC 键（仅数值转换），不受 module_filter 影响",
        ],
    }
    if truncated:
        out["modules_truncated"] = True
        out["notes"].append(f"外设前缀数超过输出上限 {_MAX_MODULES}，已截断")
    return out


def _collect_conf_and_main(root: Path, profile) -> tuple[list[str], list[str]]:
    """降级路径：在 writable_dirs / guarded_user_code_dirs 内查找配置头文件与 main.c。

    走 path_guard.check_read_path 逐个校验（.h / .c 不在只读后缀黑名单），
    剔除黑名单子目录与 .bak 备份文件，各限 _MAX_CONFIG_HEADERS 个。
    """
    conf_files: list[str] = []
    main_files: list[str] = []
    seen: set[str] = set()
    scan_dirs = sorted({*profile.writable_dirs, *profile.guarded_user_code_dirs})

    for d in scan_dirs:
        base = root / d.replace("/", os.sep)
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            # 黑名单子目录剪枝（白名单目录内按约定不含，保险起见仍剪）
            dirnames[:] = [
                x for x in dirnames
                if not any(path_guard.match_dir_entry(
                    os.path.relpath(os.path.join(dirpath, x), str(root)).replace("\\", "/"),
                    e)
                    for e in path_guard.SYSTEM_READONLY_BLACKLIST)
            ]
            for fn in filenames:
                lower = fn.lower()
                if ".bak" in lower:
                    continue  # 备份文件一律不参与
                is_conf = any(fnmatch.fnmatch(lower, pat) for pat in _CONF_HEADER_PATTERNS)
                if not is_conf and lower != "main.c":
                    continue
                rel = os.path.relpath(os.path.join(dirpath, fn), str(root)).replace("\\", "/")
                if rel.lower() in seen:
                    continue
                dec = path_guard.check_read_path(str(root), rel, profile)
                if not dec.allowed:
                    continue
                seen.add(rel.lower())
                if is_conf and len(conf_files) < _MAX_CONFIG_HEADERS:
                    conf_files.append(rel)
                elif lower == "main.c" and len(main_files) < _MAX_CONFIG_HEADERS:
                    main_files.append(rel)
    return conf_files, main_files


def _hardware_fallback(root: Path, profile, module_filter: str | None) -> dict:
    """无 .ioc 降级：.uvprojx 芯片宏 + 配置头文件启用模块 + main.c 初始化函数摘要。

    工程内无 .ioc 缺失的真实样本可验，允许相对粗糙（任务约定）：
    目标是"不崩溃、给出降级标识"，不做精细的语义归类。
    """
    adapter = KeilAdapter(root, profile.uvprojx_path)
    try:
        targets = adapter.parse_build_targets()
    except Exception as e:
        return _err("UVPROJX_PARSE_FAILED", f".uvprojx 解析失败（{profile.uvprojx_path}）: {e}")
    if not targets:
        return _err("UVPROJX_NO_TARGETS", f".uvprojx 中没有任何 <Target>: {profile.uvprojx_path}")

    names = [t.name for t in targets]
    active = targets[names.index(profile.active_target)] if profile.active_target in names else targets[0]
    notes: list[str] = []
    if active.name != profile.active_target:
        notes.append(f"配置 active_target={profile.active_target!r} 不在 .uvprojx 中，取第一个 Target {active.name!r}")

    mf = (module_filter or "").strip()
    conf_files, main_files = _collect_conf_and_main(root, profile)

    enabled_modules: list[str] = []
    for rel in conf_files:
        text = _read_text_file(root / rel.replace("/", os.sep))
        if text is None:
            notes.append(f"配置头文件读取失败，跳过: {rel}")
            continue
        for m in _DEFINE_RE.finditer(text):
            name = m.group(1)
            if not (name.endswith("_MODULE_ENABLED") or name.startswith("USE_")):
                continue
            if mf and not _substring_match(name, mf):
                continue
            if name not in enabled_modules:
                enabled_modules.append(name)

    init_functions: list[dict] = []
    for rel in main_files:
        text = _read_text_file(root / rel.replace("/", os.sep))
        if text is None:
            notes.append(f"main.c 读取失败，跳过: {rel}")
            continue
        for m in _MX_INIT_RE.finditer(text):
            mod = m.group(1)
            if mf and not _substring_match(mod, mf):
                continue
            func = f"MX_{mod}_Init"
            if not any(item["function"] == func for item in init_functions):
                init_functions.append({"function": func, "module": mod, "rel_path": rel})

    return {
        "ok": True,
        "project_root": str(root),
        "data_source": "fallback_uvprojx_and_init_code",
        "uvprojx_path": profile.uvprojx_path,
        "active_target": active.name,
        "device": active.device,
        "defines": active.defines,
        "module_filter": mf or None,
        "config_header_files": conf_files,
        "enabled_modules": enabled_modules,
        "init_functions": init_functions,
        "notes": notes + [
            "工程根下未找到 .ioc（或配置的 ioc_path 未命中），已降级为 "
            ".uvprojx 宏 + 配置头文件启用模块 + main.c 初始化函数摘要；"
            "该形态无时钟频率等精确数据",
        ],
    }


def inspect_hardware_config(
    project_root: str,
    module_filter: str | None = None,
    profile_path: str | None = None,
) -> dict:
    """读取工程硬件配置（纯只读）：有 .ioc 时忠实转录键值对，无 .ioc 时降级。

    module_filter：可选，按外设名前缀过滤（.ioc 场景，如 "TIM" 命中
    TIM1/TIM2/TIM3...；大小写不敏感）；降级场景对启用宏与初始化函数
    做大小写不敏感子串过滤（HAL_TIM_MODULE_ENABLED / MX_TIM1_Init 带
    前缀，子串匹配更合理）。clocks 时钟便利视图不受过滤影响。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    拒绝时返回 {"ok": False, "error_code", "reason"}，绝不静默返回空结果。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err

    ioc_rel, ioc_abs, notes = _locate_ioc(root, profile)
    if ioc_abs is not None:
        result = _hardware_from_ioc(root, ioc_rel, ioc_abs, module_filter)
        if notes:
            result["notes"] = notes + result["notes"]
        return result
    return _hardware_fallback(root, profile, module_filter)


# --------------------------------------------------------------------------
# 工具 7：query_svd
# --------------------------------------------------------------------------

def _parse_hex(text: str | None) -> int | None:
    """SVD hexNumber 解析（"0x40010000"），兼容缺 0x 前缀；非法返回 None。"""
    s = (text or "").strip()
    if not s:
        return None
    try:
        return int(s, 16)
    except ValueError:
        return None


def _parse_number(text: str | None) -> int | None:
    """SVD number 解析（bitOffset / bitWidth 十进制），兼容 0x 前缀；非法返回 None。"""
    s = (text or "").strip()
    if not s:
        return None
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return None


def _hex_addr(value: int, width: int = 8) -> str:
    return f"0x{value:0{width}X}"


def _rank_candidates(names: list[str], query: str) -> list[str]:
    """NOT_FOUND 候选名排序：与查询名双向子串相关的排最前（打错名时优先
    提示相似项，如查 TIM11 提示 TIM1/TIM8/TIM12），其余按字母序。"""
    q = query.casefold()

    def key(n: str):
        nl = n.casefold()
        related = len(q) >= 2 and (q in nl or nl in q)
        return (0 if related else 1, nl)

    return sorted(names, key=key)


def _hex_off(value: int) -> str:
    """寄存器偏移短格式，最小 2 位十六进制（0x00 / 0x0C / 0x44），
    与 SVD 原文风格一致；基址 / 绝对地址用 8 位宽。"""
    return f"0x{value:02X}"


def _iter_registers_el(node, cluster_offset: int = 0):
    """递归产出 (register元素, 累计偏移)。兼容 CMSIS-SVD 的 <cluster> 嵌套
    （register 的 addressOffset 相对 cluster 地址；实测 STM32H743.svd 无
    cluster，此处按标准兼容处理）。cluster 内可再嵌套 cluster/register。"""
    """_iter_register_elements 的递归实现（cluster 内可再嵌套 cluster/register）。"""
    for child in node:
        if child.tag == "register":
            yield child, cluster_offset
        elif child.tag == "cluster":
            off = _parse_hex(child.findtext("addressOffset"))
            if off is not None:
                yield from _iter_registers_el(child, cluster_offset + off)


def _collect_registers(pe_el, peripheral_index: dict, visited: set | None = None) -> list[dict]:
    """收集外设寄存器定义列表，处理 derivedFrom 继承（防环）。

    每条 = {name, offset, reset_value, access, description}；
    派生外设（无 <registers> 节点）沿 derivedFrom 链取祖先定义；
    继承失败（祖先缺失/环）返回空列表并在查询结果中体现。
    """
    if visited is None:
        visited = set()
    own_name = (pe_el.findtext("name") or "").casefold()
    if own_name in visited:
        return []  # derivedFrom 环，终止
    visited.add(own_name)

    registers_el = pe_el.find("registers")
    if registers_el is not None:
        out = []
        for rg_el, cluster_off in _iter_registers_el(registers_el):
            out.append(_register_info(rg_el, cluster_off))
        return out

    derived = pe_el.get("derivedFrom")
    if derived:
        parent = peripheral_index.get(derived.casefold())
        if parent is not None:
            return _collect_registers(parent, peripheral_index, visited)
    return []


def _register_info(rg_el, cluster_offset: int = 0) -> dict:
    off = _parse_hex(rg_el.findtext("addressOffset")) or 0
    return {
        "name": (rg_el.findtext("name") or "").strip(),
        "offset": cluster_offset + off,
        "reset_value": _parse_hex(rg_el.findtext("resetValue")),
        "access": (rg_el.findtext("access") or "").strip() or None,
        "description": (rg_el.findtext("description") or "").strip() or None,
    }


def _find_register_element(pe_el, index: dict, name_cf: str, visited: set | None = None):
    """按名（casefold）找寄存器 XML 元素；派生外设沿 derivedFrom 链找（防环）。

    自身有 <registers> 但无此名时不再沿链（真实定义以自身为准）。
    """
    if visited is None:
        visited = set()
    own = (pe_el.findtext("name") or "").casefold()
    if own in visited:
        return None
    visited.add(own)
    regs_el = pe_el.find("registers")
    if regs_el is not None:
        for rg_el, _off in _iter_registers_el(regs_el):
            if (rg_el.findtext("name") or "").strip().casefold() == name_cf:
                return rg_el
        return None
    df = pe_el.get("derivedFrom")
    if df:
        parent = index.get(df.casefold())
        if parent is not None:
            return _find_register_element(parent, index, name_cf, visited)
    return None


def _field_bits(f_el) -> tuple[int, int] | None:
    """位域起止位解析：兼容 bitOffset/bitWidth（标准主形态）与
    bitRange "[15:0]"、lsb/msb 两种标准备选形态。返回 (bit_offset, bit_width)。"""
    bo = _parse_number(f_el.findtext("bitOffset"))
    if bo is not None:
        bw = _parse_number(f_el.findtext("bitWidth"))
        return bo, (bw if bw is not None else 1)
    br = (f_el.findtext("bitRange") or "").strip()
    m = re.match(r"^\[(\d+):(\d+)\]$", br)
    if m:
        high, low = int(m.group(1)), int(m.group(2))
        return low, high - low + 1
    lsb = _parse_number(f_el.findtext("lsb"))
    if lsb is not None:
        msb = _parse_number(f_el.findtext("msb"))
        return lsb, (msb - lsb + 1 if msb is not None else 1)
    return None


def query_svd(
    project_root: str,
    peripheral: str,
    register: str | None = None,
    field: str | None = None,
    profile_path: str | None = None,
) -> dict:
    """查询 CMSIS-SVD（profile.svd_path）：外设基址 → 寄存器 → 位域三级递进。

    名称大小写不敏感；三级都传时返回单一位域完整信息；各级匹配不到时
    返回 PERIPHERAL_NOT_FOUND / REGISTER_NOT_FOUND / FIELD_NOT_FOUND，
    并在该层级列出实际存在的候选名（前若干个）。

    profile_path：可选，显式指定 .stm32_copilot.yaml 位置（默认工程根下）。
    """
    root = Path(project_root)
    if not root.is_dir():
        return _err("PROJECT_ROOT_NOT_FOUND", f"工程根目录不存在: {project_root!r}")
    if not isinstance(peripheral, str) or not peripheral.strip():
        return _err("INVALID_PARAM", "peripheral 必填（如 \"TIM1\"）")
    peripheral = peripheral.strip()
    reg_name = register.strip() if isinstance(register, str) and register.strip() else None
    fld_name = field.strip() if isinstance(field, str) and field.strip() else None

    profile, err = _load_profile_or_error(str(root), profile_path)
    if err:
        return err
    if not profile.svd_path:
        return _err(
            "SVD_PATH_MISSING",
            "工程画像未配置 project.svd_path；请先运行 init_project_profile "
            "（提供 svd_search_roots）探测 SVD 路径并确认落盘",
        )
    svd_p = Path(profile.svd_path)
    if not svd_p.is_file():
        return _err("SVD_FILE_NOT_FOUND", f"配置的 SVD 文件不存在: {profile.svd_path}")
    try:
        tree = ET.parse(svd_p)
    except ET.ParseError as e:
        return _err("SVD_PARSE_FAILED", f"SVD XML 解析失败（{profile.svd_path}）: {e}")

    peripherals_el = tree.getroot().find("peripherals")
    if peripherals_el is None:
        return _err("SVD_PARSE_FAILED", f"SVD 缺少 <peripherals> 节点: {profile.svd_path}")

    # 索引与候选名（保持 SVD 原文顺序与大小写）
    pe_els = peripherals_el.findall("peripheral")
    index = {}
    all_names: list[str] = []
    for pe in pe_els:
        nm = (pe.findtext("name") or "").strip()
        if nm:
            all_names.append(nm)
            index[nm.casefold()] = pe

    pe_el = index.get(peripheral.casefold())
    if pe_el is None:
        ranked = _rank_candidates(all_names, peripheral)
        cand = ", ".join(ranked[:_MAX_CANDIDATES])
        return _err(
            "PERIPHERAL_NOT_FOUND",
            f"SVD 中不存在外设 {peripheral!r}；可用外设共 {len(all_names)} 个，"
            f"前 {_MAX_CANDIDATES} 个（相关在前）: {cand}",
        )

    base_raw = _parse_hex(pe_el.findtext("baseAddress"))
    if base_raw is None:
        return _err("SVD_PARSE_FAILED",
                    f"外设 {pe_el.findtext('name')} 的 baseAddress 缺失或非法")
    derived_from = pe_el.get("derivedFrom")

    regs = _collect_registers(pe_el, index)
    if not regs and reg_name is not None:
        reg_l = reg_name.casefold()
        return _err(
            "REGISTER_NOT_FOUND",
            f"外设 {pe_el.findtext('name')} 无寄存器定义"
            + (f"（derivedFrom={derived_from!r} 且祖先链解析失败）" if derived_from else "")
            + f"，无法查询寄存器 {reg_name!r}",
        )

    # ---- 层级 1：外设 → 寄存器列表 ----
    regs_sorted = sorted(regs, key=lambda r: r["offset"])
    periph_name = (pe_el.findtext("name") or peripheral).strip()
    out: dict = {
        "ok": True,
        "project_root": str(root),
        "svd_path": str(svd_p),
        "peripheral": periph_name,
        "base_address": _hex_addr(base_raw),
        "derived_from": derived_from,
        "register_count": len(regs_sorted),
        "registers": [
            {
                "name": r["name"],
                "address_offset": _hex_off(r["offset"]),
                "absolute_address": _hex_addr(base_raw + r["offset"]),
                "description": r["description"],
            }
            for r in regs_sorted[:_MAX_REGISTERS]
        ],
    }
    if len(regs_sorted) > _MAX_REGISTERS:
        out["registers_truncated"] = True
    if reg_name is None:
        return out

    # ---- 层级 2：寄存器 → 位域列表 ----
    reg_l = reg_name.casefold()
    reg_hit = next((r for r in regs_sorted if r["name"].casefold() == reg_l), None)
    if reg_hit is None:
        cand = ", ".join(_rank_candidates([r["name"] for r in regs_sorted], reg_name)
                         [:_MAX_CANDIDATES])
        total = len(regs_sorted)
        return _err(
            "REGISTER_NOT_FOUND",
            f"外设 {periph_name} 中不存在寄存器 {reg_name!r}；"
            f"该外设共有 {total} 个寄存器，前 {_MAX_CANDIDATES} 个（相关在前）: {cand}",
        )
    reg_abs = base_raw + reg_hit["offset"]
    out.update({
        "register": reg_hit["name"],
        "address_offset": _hex_off(reg_hit["offset"]),
        "absolute_address": _hex_addr(reg_abs),
        "reset_value": _hex_addr(reg_hit["reset_value"]) if reg_hit["reset_value"] is not None else None,
        # access 缺省按 CMSIS-SVD 默认 read-write（设备/外设级未显式给出时）
        "access": reg_hit["access"] or "read-write",
        "description": reg_hit["description"],
    })

    reg_el = _find_register_element(pe_el, index, reg_l)

    fields: list[dict] = []
    if reg_el is not None:
        fields_el = reg_el.find("fields")
        if fields_el is not None:
            reg_access = reg_hit["access"] or "read-write"
            for f_el in fields_el.findall("field"):
                bits = _field_bits(f_el)
                fname = (f_el.findtext("name") or "").strip()
                fdesc = (f_el.findtext("description") or "").strip() or None
                faccess = (f_el.findtext("access") or "").strip() or reg_access
                fields.append({
                    "name": fname,
                    "bit_offset": bits[0] if bits else None,
                    "bit_width": bits[1] if bits else None,
                    "access": faccess,
                    "description": fdesc,
                })
    fields.sort(key=lambda f: (f["bit_offset"] is None, f["bit_offset"] if f["bit_offset"] is not None else 0))
    out["field_count"] = len(fields)
    out["fields"] = fields[:_MAX_FIELDS]
    if len(fields) > _MAX_FIELDS:
        out["fields_truncated"] = True
    if fld_name is None:
        return out

    # ---- 层级 3：单一位域完整信息 ----
    fld_l = fld_name.casefold()
    fld_hit = next((f for f in fields if f["name"].casefold() == fld_l), None)
    if fld_hit is None:
        cand = ", ".join(_rank_candidates([f["name"] for f in fields], fld_name)
                         [:_MAX_CANDIDATES])
        return _err(
            "FIELD_NOT_FOUND",
            f"寄存器 {periph_name}/{reg_hit['name']} 中不存在位域 {fld_name!r}；"
            f"该寄存器共有 {len(fields)} 个位域，前 {_MAX_CANDIDATES} 个（相关在前）: {cand}",
        )
    low = fld_hit["bit_offset"]
    width = fld_hit["bit_width"]
    out["field"] = fld_hit["name"]
    # 位域核心信息提升到顶层（验收与 LLM 消费都按顶层取）
    out["bit_offset"] = low
    out["bit_width"] = width
    out["bit_range"] = f"[{low + width - 1}:{low}]" if low is not None and width else None
    out["access"] = fld_hit["access"]
    out["description"] = fld_hit["description"]
    return out


# --------------------------------------------------------------------------
# 工具 8：calc_embedded_math
# --------------------------------------------------------------------------

class _ParamError(ValueError):
    """calc_embedded_math 参数缺失 / 非法，message 直接进 reason。"""


def _req_num(params: dict, key: str) -> float:
    v = params.get(key)
    if v is None:
        raise _ParamError(f"缺少必填参数 {key!r}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _ParamError(f"参数 {key!r} 必须是数值，收到 {v!r}")
    return float(v)


def _req_pos_num(params: dict, key: str) -> float:
    v = _req_num(params, key)
    if v <= 0:
        raise _ParamError(f"参数 {key!r} 必须大于 0，收到 {v!r}")
    return v


def _req_reg_int(params: dict, key: str) -> int:
    """寄存器类参数（PSC / ARR / CCR）：整数（999.0 视作 999，999.5 拒绝）。"""
    v = params.get(key)
    if v is None:
        raise _ParamError(f"缺少必填参数 {key!r}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _ParamError(f"参数 {key!r} 必须是整数值（寄存器值），收到 {v!r}")
    if v != int(v):
        raise _ParamError(f"参数 {key!r} 必须是整数（寄存器值不接受小数），收到 {v!r}")
    return int(v)


def _opt_choice(params: dict, key: str, choices: tuple, default) -> object:
    v = params.get(key, default)
    if v not in choices:
        raise _ParamError(f"参数 {key!r} 只接受 {choices}，收到 {v!r}")
    return v


def _fmt_seconds(s: float) -> str:
    """人读时间单位：s / ms / µs / ns 自动选择（3 位有效小数）。"""
    if s >= 1:
        return f"{s:.4g} s"
    if s >= 1e-3:
        return f"{s * 1e3:.4g} ms"
    if s >= 1e-6:
        return f"{s * 1e6:.4g} µs"
    return f"{s * 1e9:.4g} ns"


def _solve_psc_arr(fclk: float, total_div: float, factor_max: int) -> tuple[int, int, float]:
    """反推 PSC/ARR：在寄存器范围内找 (psc+1)×(arr+1) 最接近 total_div 的组合。

    factor_max = 分频因子上限 = 2^位宽（ARR 最大值 2^bits-1，因子 = ARR+1）。
    psc+1 ∈ [max(1, ceil(d/factor_max)), min(65536, floor(d))]，每个 psc1 取
    arr1 = round(d/psc1)（钳到 [1, factor_max]），误差 = |组合分频 - d|。
    平手时取 arr 更大者（计数分辨率更高）。
    返回 (psc, arr, 实际频率)。无解（total_div > 65536×factor_max）抛 _ParamError。
    """
    if total_div > 65536 * factor_max:
        bits = factor_max.bit_length() - 1
        raise _ParamError(
            f"目标值超出定时器分频范围：所需总分频 {total_div:.6g} 超过 "
            f"65536×{factor_max}（PSC 恒 16 位、ARR 按 {bits} 位计数器上限），"
            "请提高目标频率/降低目标周期或使用 32 位定时器（TIM2/TIM5）")
    if total_div < 1:
        raise _ParamError("目标频率不能超过定时器时钟 fclk（最小分频系数为 1）")

    lo = max(1, int(-(-total_div // factor_max)))      # ceil(d / factor_max)
    hi = min(65536, int(total_div))
    best = None
    for psc1 in range(lo, hi + 1):
        arr1 = int(round(total_div / psc1))
        if arr1 < 1:
            arr1 = 1
        elif arr1 > factor_max:
            arr1 = factor_max
        div = psc1 * arr1
        err = abs(div - total_div)
        cand = (err, -arr1, psc1, arr1)  # 误差小优先；平手取 arr 大（-arr1 升序）
        if best is None or cand < best:
            best = cand
    err, _neg, psc1, arr1 = best
    psc, arr = psc1 - 1, arr1 - 1
    return psc, arr, fclk / (psc1 * arr1)


def _timer_width_policy(params: dict) -> tuple[int, list[str]]:
    """解析 timer_width（16/32），返回 (计数器位宽 bits, notes)。

    依据 RM0433：TIM1/TIM8 计数器与 ARR 均为 16 位（§38.3.1 / §38.4.14
    ARR[15:0]），TIM2/TIM5 为 32 位（§39.3），其余通用定时器 16 位。
    未显式指定时默认按 16 位并在 notes 说明假设。
    """
    notes: list[str] = []
    tw = params.get("timer_width", 16)
    if tw not in (16, 32):
        raise _ParamError(f"参数 timer_width 只接受 16 或 32，收到 {tw!r}")
    if "timer_width" not in params:
        notes.append(
            "未指定 timer_width，默认按 16 位计数器（TIM1/TIM8 及通用定时器，"
            "RM0433 §38.3 / §38.4.14）；32 位计数器仅 TIM2/TIM5（RM0433 §39.3），"
            "对应场景请传 timer_width=32")
    return tw, notes


def _width_warnings(psc: int, arr: int, bits: int) -> list[str]:
    """寄存器位宽溢出检查：PSC 恒 16 位；ARR 按计数器位宽。溢出给警告不截断。"""
    warnings: list[str] = []
    if psc > 0xFFFF:
        warnings.append(
            f"PSC={psc} 超出 16 位寄存器上限 65535（PSC 在所有 STM32 定时器上均为"
            "16 位，RM0433 §38.3.1），该结果不可写入寄存器")
    arr_reg_max = 2 ** bits - 1
    if arr > arr_reg_max:
        warnings.append(
            f"ARR={arr} 超出 {bits} 位计数器上限 {arr_reg_max}，该结果不可写入寄存器；"
            "请增大 PSC 或提高目标频率")
    return warnings


def _calc_timer_pwm(params: dict) -> dict:
    """timer_pwm：频率公式 RM0433 §38.3.1；占空比 = CCRx/(ARR+1)（§38.3.10）。"""
    bits, notes = _timer_width_policy(params)
    fclk = _req_pos_num(params, "fclk")
    has_psc, has_arr = "psc" in params, "arr" in params
    has_target = "target_freq" in params
    warnings: list[str] = []

    if has_target:
        if has_psc or has_arr:
            raise _ParamError("target_freq 与 psc/arr 互斥：求解方向只给 target_freq，正向计算只给 psc+arr")
        target = _req_pos_num(params, "target_freq")
        psc, arr, actual = _solve_psc_arr(fclk, fclk / target, 2 ** bits)
        err_pct = (actual - target) / target * 100.0
        warnings.extend(_width_warnings(psc, arr, bits))
        return {
            "ok": True, "calc_type": "timer_pwm", "direction": "solve",
            "fclk": fclk, "target_freq": target,
            "psc": psc, "arr": arr,
            "psc_reg": psc, "arr_reg": arr,
            "actual_freq": actual,
            "error_percent": err_pct,
            "formula": (
                f"实际频率 = fclk / ((PSC+1) × (ARR+1))，选 PSC={psc}、ARR={arr} → "
                f"{fclk:.0f} / (({psc}+1) × ({arr}+1)) = {actual:.6g} Hz "
                f"（目标 {target:.6g} Hz，误差 {err_pct:+.4g}%）"),
            "warnings": warnings,
            "notes": notes,
        }

    if not (has_psc and has_arr):
        raise _ParamError(
            "timer_pwm 需要 psc+arr（正向算实际频率）或 target_freq（反向求解），"
            "收到不完整")
    psc = _req_reg_int(params, "psc")
    arr = _req_reg_int(params, "arr")
    if psc < 0 or arr < 0:
        raise _ParamError(f"psc/arr 不能为负（寄存器无符号）：psc={psc}, arr={arr}")
    actual = fclk / ((psc + 1) * (arr + 1))
    err_pct = None
    if "expected_freq" in params:
        expected = _req_pos_num(params, "expected_freq")
        err_pct = (actual - expected) / expected * 100.0
    out: dict = {
        "ok": True, "calc_type": "timer_pwm", "direction": "forward",
        "fclk": fclk, "psc": psc, "arr": arr,
        "actual_freq": actual,
        "error_percent": err_pct,
        "formula": (
            f"实际频率 = fclk / ((PSC+1) × (ARR+1)) = {fclk:.0f} / "
            f"(({psc}+1) × ({arr}+1)) = {actual:.6g} Hz"),
    }
    if "ccr" in params:
        ccr = _req_reg_int(params, "ccr")
        if ccr < 0 or ccr > arr:
            raise _ParamError(f"ccr 必须在 [0, arr] 内（PWM mode 1 比较值）：ccr={ccr}, arr={arr}")
        duty = ccr / (arr + 1) * 100.0
        out["ccr"] = ccr
        out["duty_percent"] = duty
        out["formula"] += f"；占空比 = CCR / (ARR+1) = {ccr} / ({arr}+1) = {duty:.6g}%"
    warnings.extend(_width_warnings(psc, arr, bits))
    out["warnings"] = warnings
    out["notes"] = notes
    return out


def _calc_timer_period(params: dict) -> dict:
    """timer_period：更新事件周期 = (PSC+1) × (ARR+1) / fclk（RM0433 §38.3.1）。"""
    bits, notes = _timer_width_policy(params)
    fclk = _req_pos_num(params, "fclk")
    warnings: list[str] = []

    if "target_period" in params:
        if "psc" in params or "arr" in params:
            raise _ParamError("target_period 与 psc/arr 互斥：求解方向只给 target_period，正向计算只给 psc+arr")
        target = _req_pos_num(params, "target_period")
        total_div = fclk * target
        psc, arr, actual_freq = _solve_psc_arr(fclk, total_div, 2 ** bits)
        period = (psc + 1) * (arr + 1) / fclk
        err_pct = (period - target) / target * 100.0
        warnings.extend(_width_warnings(psc, arr, bits))
        return {
            "ok": True, "calc_type": "timer_period", "direction": "solve",
            "fclk": fclk, "target_period_s": target,
            "psc": psc, "arr": arr,
            "update_period_s": period,
            "update_period": _fmt_seconds(period),
            "actual_freq": actual_freq,
            "error_percent": err_pct,
            "formula": (
                f"更新周期 = (PSC+1) × (ARR+1) / fclk，选 PSC={psc}、ARR={arr} → "
                f"({psc}+1) × ({arr}+1) / {fclk:.0f} = {period:.6g} s "
                f"（≈{_fmt_seconds(period)}，目标 {target:.6g} s，误差 {err_pct:+.4g}%）"),
            "warnings": warnings,
            "notes": notes,
        }

    if "psc" not in params or "arr" not in params:
        raise _ParamError(
            "timer_period 需要 psc+arr（正向算周期）或 target_period（反向求解），"
            "收到不完整")
    psc = _req_reg_int(params, "psc")
    arr = _req_reg_int(params, "arr")
    if psc < 0 or arr < 0:
        raise _ParamError(f"psc/arr 不能为负（寄存器无符号）：psc={psc}, arr={arr}")
    period = (psc + 1) * (arr + 1) / fclk
    warnings.extend(_width_warnings(psc, arr, bits))
    return {
        "ok": True, "calc_type": "timer_period", "direction": "forward",
        "fclk": fclk, "psc": psc, "arr": arr,
        "update_period_s": period,
        "update_period": _fmt_seconds(period),
        "actual_freq": fclk / ((psc + 1) * (arr + 1)),
        "error_percent": None,
        "formula": (
            f"更新周期 = (PSC+1) × (ARR+1) / fclk = ({psc}+1) × ({arr}+1) / "
            f"{fclk:.0f} = {period:.6g} s（≈{_fmt_seconds(period)}）"),
        "warnings": warnings,
        "notes": notes,
    }


def _calc_uart_baud(params: dict) -> dict:
    """uart_baud：RM0433 §48.5.7（OVER8=0: baud = ker_ck_pres / USARTDIV，BRR 整数直写；
    OVER8=1: baud = 2×ker_ck_pres / USARTDIV，BRR 按位域规则编码）；USARTDIV ≥ 16。"""
    fclk = _req_pos_num(params, "fclk")
    target = _req_pos_num(params, "target_baud")
    oversampling = _opt_choice(params, "oversampling", (16, 8), 16)
    mul = 2.0 if oversampling == 8 else 1.0
    warnings: list[str] = []
    notes: list[str] = []

    div_exact = mul * fclk / target
    div_int = int(round(div_exact))
    if div_int < 16:
        warnings.append(
            f"USARTDIV={div_int} 小于 16（RM0433 §48.5.7 要求 OVER8={oversampling} 时 "
            "USARTDIV ≥ 16），该波特率配置不可靠，请降低目标波特率或提高时钟")
    if div_int > 0xFFFF:
        warnings.append(
            f"USARTDIV={div_int} 超出 BRR 16 位有效上限 0xFFFF，该结果不可写入寄存器")

    if oversampling == 8:
        # BRR 编码（RM0433 §48.5.7）：BRR[15:4]=USARTDIV[15:4]，BRR[3]=0，
        # BRR[2:0]=USARTDIV[3:0]>>1 —— 低 1 位信息丢失，硬件实际分频按恢复值计
        brr_reg = (div_int & 0xFFF0) | ((div_int & 0x0F) >> 1)
        div_used = (div_int & 0xFFF0) | ((div_int & 0x0E))
        notes.append(
            "OVER8=1 时 BRR[2:0]=USARTDIV[3:0]>>1、BRR[3]=0（RM0433 §48.5.7），"
            "USARTDIV 最低位丢失，误差按硬件实际恢复的分频值计算")
    else:
        brr_reg = div_int  # OVER8=0：BRR = USARTDIV 整数直写
        div_used = div_int

    actual = mul * fclk / div_used if div_used > 0 else float("inf")
    err_pct = (actual - target) / target * 100.0
    return {
        "ok": True, "calc_type": "uart_baud",
        "fclk": fclk, "target_baud": target, "oversampling": oversampling,
        "usartdiv_exact": div_exact,
        "brr": brr_reg,
        "brr_hex": _hex_addr(brr_reg, 4),
        "actual_baud": actual,
        "error_percent": err_pct,
        "formula": (
            f"USARTDIV = {'2 × ' if oversampling == 8 else ''}fclk / 目标波特率 = "
            f"{'2 × ' if oversampling == 8 else ''}{fclk:.0f} / {target:.0f} = "
            f"{div_exact:.4g} → BRR = {div_int} → 实际波特率 = "
            f"{'2 × ' if oversampling == 8 else ''}{fclk:.0f} / {div_used} = "
            f"{actual:.6g} baud（误差 {err_pct:+.4g}%）"),
        "warnings": warnings,
        "notes": notes,
    }


def _calc_encoder_rpm(params: dict) -> dict:
    """encoder_rpm：TI12（SMS=011）在 TI1/TI2 上升/下降沿均计数（RM0433 §38.3.22），
    每转计数 = 4 × 编码器线数；转速 RPM = 脉冲数 / (倍频 × PPR) / 采样时间 × 60。"""
    pulses = _req_num(params, "pulse_count")
    if pulses < 0:
        raise _ParamError(f"pulse_count 不能为负（编码器计数量），收到 {pulses!r}")
    ppr = _req_pos_num(params, "encoder_ppr")
    mode = _opt_choice(params, "mode", ("ti12", "ti1", "ti2"), "ti12")
    # 采样时间二选一（秒或毫秒）
    has_s, has_ms = "sample_time_s" in params, "sample_time_ms" in params
    if has_s and has_ms:
        raise _ParamError("sample_time_s 与 sample_time_ms 只传其一")
    if not (has_s or has_ms):
        raise _ParamError("缺少采样时间：sample_time_s（秒）或 sample_time_ms（毫秒）二选一")
    if has_s:
        t_s = _req_pos_num(params, "sample_time_s")
    else:
        t_s = _req_pos_num(params, "sample_time_ms") / 1000.0

    factor = 4 if mode == "ti12" else 1  # SMS=011 双边沿 4 倍频；单边沿模式 1 倍
    if pulses == 0:
        rpm = 0.0
    else:
        rpm = pulses / (factor * ppr) / t_s * 60.0
    notes = []
    if mode != "ti12":
        notes.append(
            f"mode={mode} 为单边沿计数（SMS={'001' if mode == 'ti2' else '010'}，"
            "RM0433 §38.3.22），倍频系数 1；本工程 TIM1 为 TI12 四倍频模式")
    return {
        "ok": True, "calc_type": "encoder_rpm",
        "pulse_count": pulses, "encoder_ppr": ppr,
        "mode": mode, "quadrature_factor": factor,
        "sample_time_s": t_s,
        "rpm": rpm,
        "rev_per_sample": pulses / (factor * ppr) if pulses else 0.0,
        "formula": (
            f"转速 = 脉冲数 / (倍频系数 × 编码器线数) / 采样时间 × 60 = "
            f"{pulses:.0f} / ({factor} × {ppr:.0f}) / {t_s:.6g} × 60 = {rpm:.6g} RPM"),
        "warnings": [],
        "notes": notes,
    }


# RM0433 §25.4.13 SMP[2:0] 采样档位（ADC 时钟周期数）→ CubeMX 枚举名映射
_ADC_SAMPLE_ENUMS = {
    "ADC_SAMPLETIME_1CYCLE_5": 1.5,
    "ADC_SAMPLETIME_2CYCLES_5": 2.5,
    "ADC_SAMPLETIME_8CYCLES_5": 8.5,
    "ADC_SAMPLETIME_16CYCLES_5": 16.5,
    "ADC_SAMPLETIME_32CYCLES_5": 32.5,
    "ADC_SAMPLETIME_64CYCLES_5": 64.5,
    "ADC_SAMPLETIME_387CYCLES_5": 387.5,
    "ADC_SAMPLETIME_810CYCLES_5": 810.5,
}

# TSAR（逐次逼近时间，ADC 时钟周期数）按分辨率：14bit=7.5 为 RM0433 §25.4.17
# 手册原文；其余分辨率按器件 datasheet 惯例给出（结果中注明，提示对照具体器件）
_ADC_SAR_CYCLES = {16: 8.5, 14: 7.5, 12: 6.5, 10: 5.5, 8: 4.5}


def _calc_adc_sample_time(params: dict) -> dict:
    """adc_sample_time：采样时间 = 档位周期数 / ADC 时钟（RM0433 §25.4.13）；
    可选按分辨率附总转换时间 TCONV = TSMPL + TSAR（§25.4.17）。"""
    adc_clock = _req_pos_num(params, "adc_clock")
    has_cycles = "sample_cycles" in params
    has_enum = "sample_time_enum" in params
    if has_cycles and has_enum:
        raise _ParamError("sample_cycles 与 sample_time_enum 只传其一")
    if not (has_cycles or has_enum):
        raise _ParamError(
            "缺少采样档位：sample_cycles（ADC 时钟周期数，如 387.5）或 "
            "sample_time_enum（CubeMX 枚举名，如 ADC_SAMPLETIME_387CYCLES_5）二选一")
    if has_enum:
        enum = params["sample_time_enum"]
        if not isinstance(enum, str) or enum not in _ADC_SAMPLE_ENUMS:
            raise _ParamError(
                f"sample_time_enum 必须是 {_ADC_SAMPLE_ENUMS and sorted(_ADC_SAMPLE_ENUMS)} 之一，"
                f"收到 {enum!r}")
        cycles = _ADC_SAMPLE_ENUMS[enum]
        cycles_desc = f"{cycles}（{enum}）"
    else:
        cycles = _req_pos_num(params, "sample_cycles")
        cycles_desc = f"{cycles:.4g}"

    t_sample = cycles / adc_clock
    formula = f"采样时间 = 档位周期数 / ADC时钟 = {cycles_desc} / {adc_clock:.0f} = {_fmt_seconds(t_sample)}"
    warnings: list[str] = []
    notes = ["ADC 时钟可取自 inspect_hardware_config 输出的 clocks.ADCFreq_Value"
             "（本工程 .ioc 为 30000000 Hz）"]

    resolution = params.get("resolution")
    t_conv = None
    if resolution is not None:
        if resolution not in _ADC_SAR_CYCLES:
            raise _ParamError(
                f"参数 resolution 只接受 {sorted(_ADC_SAR_CYCLES)}，收到 {resolution!r}")
        sar = _ADC_SAR_CYCLES[resolution]
        t_conv = (cycles + sar) / adc_clock
        formula += (f"；总转换时间 TCONV = TSMPL + TSAR({resolution}位={sar}) = "
                    f"({cycles} + {sar}) / {adc_clock:.0f} = {_fmt_seconds(t_conv)}")
        if resolution != 14:
            notes.append(
                f"TSAR={sar} 为 {resolution} 位分辨率的器件 datasheet 惯例值，"
                "RM0433 §25.4.17 仅原文给出 14 位 = 7.5 周期；精确值请对照所用器件 datasheet")

    return {
        "ok": True, "calc_type": "adc_sample_time",
        "adc_clock": adc_clock,
        "sample_cycles": cycles,
        "sample_time_s": t_sample,
        "sample_time": _fmt_seconds(t_sample),
        "resolution": resolution,
        "total_conv_time_s": t_conv,
        "total_conv_time": _fmt_seconds(t_conv) if t_conv is not None else None,
        "formula": formula,
        "warnings": warnings,
        "notes": notes,
    }


_CALC_HANDLERS = {
    "timer_pwm": _calc_timer_pwm,
    "timer_period": _calc_timer_period,
    "uart_baud": _calc_uart_baud,
    "encoder_rpm": _calc_encoder_rpm,
    "adc_sample_time": _calc_adc_sample_time,
}


def calc_embedded_math(calc_type: str, params: dict | None = None) -> dict:
    """嵌入式确定性计算（纯数学，无工程上下文、只读）。

    calc_type 与 params 字段约定（各字段在对应 handler docstring 中有公式出处）：
    - timer_pwm：fclk（Hz，定时器输入时钟 CK_PSC）+ psc/arr（正向算频率，
      可附 ccr 算占空比、expected_freq 算误差）或 target_freq（反向求解
      PSC/ARR）；可选 timer_width=16/32（默认 16）。
    - timer_period：同上，正向算更新周期（update_period_s）；反向用
      target_period（秒）。
    - uart_baud：fclk（Hz，波特率时钟 usart_ker_ck_pres）、target_baud、
      可选 oversampling=16/8（默认 16）。输出 BRR、实际波特率与误差。
    - encoder_rpm：pulse_count（采样窗口内计数增量）、encoder_ppr（编码器
      线数）、sample_time_s 或 sample_time_ms、可选 mode=ti12/ti1/ti2
      （默认 ti12 四倍频）。
    - adc_sample_time：adc_clock（Hz）、sample_cycles 或 sample_time_enum
      （二选一）、可选 resolution=16/14/12/10/8（附总转换时间）。

    返回：精确数值结果 + 误差百分比（如适用）+ 位宽溢出警告 + 完整算式
    字符串 formula。
    """
    if not isinstance(calc_type, str) or calc_type not in _CALC_HANDLERS:
        return _err(
            "INVALID_CALC_TYPE",
            f"calc_type 必须是 {sorted(_CALC_HANDLERS)} 之一，收到 {calc_type!r}")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _err("INVALID_PARAMS", f"params 必须是参数字典，收到 {params!r}")
    try:
        return _CALC_HANDLERS[calc_type](params)
    except _ParamError as e:
        return _err("INVALID_PARAMS", str(e))


# --------------------------------------------------------------------------
# MCP 注册用的 schema 与描述
# --------------------------------------------------------------------------

INSPECT_HARDWARE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "module_filter": {
            "type": "string",
            "description": "可选：按外设名前缀过滤（.ioc 场景，如 TIM/RCC/NVIC/USART/DMA，"
                           "大小写不敏感）；降级场景对启用宏与初始化函数做子串过滤",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置；默认为工程根下（开发测试时可指向本项目 config/ 目录）",
        },
    },
    "required": ["project_root"],
}

INSPECT_HARDWARE_DESCRIPTION = (
    "读取工程硬件配置：有 .ioc 时忠实转录 CubeMX 键值对（外设前缀归类，含原始"
    "转义序列，不做时钟树二次推导），附 RCC 时钟频率便利视图；无 .ioc 时降级读取 "
    ".uvprojx 芯片宏、stm32*_conf.h / RTE_Components.h 启用模块与 main.c 初始化"
    "函数摘要，data_source 标识数据来源。纯只读。"
)

QUERY_SVD_SCHEMA = {
    "type": "object",
    "properties": {
        "project_root": {"type": "string", "description": "工程根目录绝对路径"},
        "peripheral": {"type": "string", "description": "外设名（如 TIM1），大小写不敏感"},
        "register": {
            "type": "string",
            "description": "可选：寄存器名（如 BDTR）；传入时返回该寄存器位域列表",
        },
        "field": {
            "type": "string",
            "description": "可选：位域名（如 MOE）；三级都传时返回单一位域完整信息",
        },
        "profile_path": {
            "type": "string",
            "description": "可选：.stm32_copilot.yaml 显式位置（svd_path 取自 profile）；默认为工程根下",
        },
    },
    "required": ["project_root", "peripheral"],
}

QUERY_SVD_DESCRIPTION = (
    "查询 CMSIS-SVD（工程画像 svd_path 指向的文件）：外设基址、寄存器偏移与"
    "绝对地址、复位值、位域起止位（bit_offset/bit_width）、读写权限与官方描述"
    "原文。三级递进查询，名称大小写不敏感，处理 derivedFrom 寄存器组继承；"
    "匹配不到时返回 NOT_FOUND 类错误码并列出该层级候选名。标准库 ElementTree "
    "解析，纯只读。"
)

CALC_MATH_SCHEMA = {
    "type": "object",
    "properties": {
        "calc_type": {
            "type": "string",
            "enum": ["timer_pwm", "timer_period", "uart_baud",
                     "encoder_rpm", "adc_sample_time"],
            "description": "计算类型：定时器 PWM 频率 / 定时器周期 / USART 波特率 / "
                           "编码器转速 / ADC 采样时间",
        },
        "params": {
            "type": "object",
            "description": "参数字典（各 calc_type 的必填/可选字段见工具描述与 "
                           "calc_embedded_math docstring；公式出处见模块 docstring）",
        },
    },
    "required": ["calc_type", "params"],
}

CALC_MATH_DESCRIPTION = (
    "嵌入式确定性计算：定时器 PWM 频率与 PSC/ARR 求解（正向/反向）、定时器"
    "更新周期、USART 波特率（BRR 量化误差）、编码器转速（TI12 四倍频）、"
    "ADC 采样时间。全部公式出自 RM0433（出处见模块 docstring），返回精确"
    "数值、误差百分比、寄存器位宽溢出警告与完整可复核算式字符串。纯数学，"
    "无工程上下文。"
)
