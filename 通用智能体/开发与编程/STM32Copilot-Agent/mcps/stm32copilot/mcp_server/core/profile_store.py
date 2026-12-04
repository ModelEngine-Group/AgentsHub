# -*- coding: utf-8 -*-
"""工程画像配置（.stm32_copilot.yaml）的读取、校验与初稿构建。

职责：
- load_profile：从工程根加载并严格校验 .stm32_copilot.yaml；
- validate_profile：返回错误清单（缺字段 / 类型不符 / root_dir 不一致）；
- build_draft_profile：由 init_project_profile 的探测结果构建配置初稿（仅内存）；
- draft_to_yaml：初稿序列化为 YAML 文本（供 preview 字段返回）；
- save_profile：落盘工具（M1 的 init_project_profile 不调用它；将来由
  显式的"用户确认落盘"流程调用，且绝不覆盖已存在文件——overwrite 必须显式为 True）；
- update_writable_dirs：读取已存在配置，仅追加/移除 writable_dirs 字段后写回
  （manage_workspace_dirs 的登记入口；文件已存在是预期，与 save_profile 语义不同）。

本模块自身只读磁盘；写函数有二：save_profile（默认拒绝覆盖）、
update_writable_dirs（读取-改字段-写回，预期覆盖）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROFILE_FILENAME = ".stm32_copilot.yaml"

# 必填字段（缺一不可），按规范第三节 schema
_REQUIRED_PROJECT_FIELDS = ("name", "root_dir", "adapter", "uvprojx_path", "active_target")
_REQUIRED_POLICY_FIELDS = ("writable_dirs", "guarded_user_code_dirs",
                           "readonly_blacklist", "readonly_extensions")

# path_guard 的系统硬编码黑名单（展示用，真正拦截在 path_guard 内强制合并）
SYSTEM_BLACKLIST_DISPLAY = ("Drivers", "Middlewares", "RTE", "Objects",
                            "Listings", "DebugConfig", "MDK-ARM")


class ProfileError(Exception):
    """工程画像配置缺失或非法。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Profile:
    """加载后的工程画像（只读视图）。raw 保留原始 dict 供透传。"""

    project_root: str
    name: str
    adapter: str
    uvprojx_path: str
    active_target: str
    library_type: str | None
    ioc_path: str | None
    chip_model: str | None
    svd_path: str | None
    keil_uv4_path: str | None = None  # UV4.exe 绝对路径（M2 run_keil_build 用，未配置为 None）
    writable_dirs: list[str] = field(default_factory=list)
    guarded_user_code_dirs: list[str] = field(default_factory=list)
    readonly_blacklist: list[str] = field(default_factory=list)
    readonly_extensions: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def default_profile_path(project_root: str | Path) -> Path:
    return Path(project_root) / PROFILE_FILENAME

# 兼容旧名（本模块内部与外部引用统一走 default_profile_path）
profile_path = default_profile_path


def load_profile(project_root: str | Path, profile_file: str | Path | None = None) -> Profile:
    """加载工程画像并校验。

    配置位置：默认工程根下的 .stm32_copilot.yaml（正式形态，规范第三节）；
    profile_file 显式指定其他位置的配置文件（仅限开发 / 测试场景——
    例如配置放在本项目 config/ 目录下、被控工程保持零写入时使用）。

    抛 ProfileError：
      PROFILE_MISSING   —— 配置不存在（提示先运行 init_project_profile 并确认落盘）
      PROFILE_INVALID   —— YAML 非法 / 缺必填字段 / 类型不符
      ROOT_DIR_MISMATCH —— 配置内 root_dir 与传入 project_root 不一致
    """
    pp = Path(profile_file) if profile_file else profile_path(project_root)
    if not pp.is_file():
        raise ProfileError(
            "PROFILE_MISSING",
            f"工程根下未找到 {PROFILE_FILENAME}（{pp}）；"
            "请先运行 init_project_profile 生成初稿，经用户确认后落盘",
        )
    try:
        data = yaml.safe_load(pp.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ProfileError("PROFILE_INVALID", f"{PROFILE_FILENAME} YAML 解析失败: {e}") from e

    errs = validate_profile(data, project_root)
    if errs:
        raise ProfileError("PROFILE_INVALID",
                           f"{PROFILE_FILENAME} 校验未通过: " + "; ".join(errs))

    proj = data["project"]
    wp = data["write_policy"]
    return Profile(
        project_root=str(project_root),
        name=proj["name"],
        adapter=proj["adapter"],
        uvprojx_path=proj["uvprojx_path"],
        active_target=proj["active_target"],
        library_type=proj.get("library_type"),
        ioc_path=proj.get("ioc_path"),
        chip_model=proj.get("chip_model"),
        svd_path=proj.get("svd_path"),
        keil_uv4_path=proj.get("keil_uv4_path"),
        writable_dirs=[str(x) for x in wp["writable_dirs"]],
        guarded_user_code_dirs=[str(x) for x in wp["guarded_user_code_dirs"]],
        readonly_blacklist=[str(x) for x in wp["readonly_blacklist"]],
        readonly_extensions=[str(x) for x in wp["readonly_extensions"]],
        raw=data,
    )


def validate_profile(data, project_root: str | Path | None = None) -> list[str]:
    """校验画像 dict，返回错误清单（空列表 = 通过）。"""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["配置根必须是映射（dict），收到 "
                f"{type(data).__name__}"]
    if not data.get("schema_version"):
        errs.append("缺少 schema_version")
    proj = data.get("project")
    if not isinstance(proj, dict):
        errs.append("缺少 project 段或其不是映射")
        proj = {}
    for k in _REQUIRED_PROJECT_FIELDS:
        v = proj.get(k)
        if v is None or (isinstance(v, str) and not v.strip()):
            errs.append(f"project.{k} 缺失或为空")
    # 可选字段 keil_uv4_path：run_keil_build 直接拿它起 subprocess，配置了就
    # 必须是非空字符串绝对路径（null 视为未配置，合法；空串/非字符串加载期报清）
    v4 = proj.get("keil_uv4_path")
    if v4 is not None and (not isinstance(v4, str) or not v4.strip()):
        errs.append("project.keil_uv4_path 配置了就必须是 UV4.exe 的非空字符串"
                    "绝对路径（不需要时请删除该字段或置为 null）")
    wp = data.get("write_policy")
    if not isinstance(wp, dict):
        errs.append("缺少 write_policy 段或其不是映射")
        wp = {}
    for k in _REQUIRED_POLICY_FIELDS:
        v = wp.get(k)
        if not isinstance(v, list):
            errs.append(f"write_policy.{k} 必须是列表")
    # root_dir 一致性：传入 project_root 时必须一致（防止拿错工程的配置）
    if project_root is not None and isinstance(proj.get("root_dir"), str):
        want = str(Path(project_root).resolve())
        got = str(Path(proj["root_dir"]).resolve())
        if want.lower() != got.lower():  # Windows 路径大小写不敏感
            errs.append(
                f"project.root_dir({got}) 与传入 project_root({want}) 不一致，"
                "疑似拿错配置文件"
            )
    return errs


# --------------------------------------------------------------------------
# 初稿构建（init_project_profile 用，只生成内存 dict + YAML 文本，不落盘）
# --------------------------------------------------------------------------

def _safe_project_name(root_dir: str) -> str:
    """由目录名生成 project.name：非 [A-Za-z0-9_] 序列替换为 _。"""
    base = Path(root_dir).name or "project"
    name = re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_")
    return name or "project"


def build_draft_profile(
    *,
    project_root: str,
    uvprojx_rel_path: str,
    targets: list[str],
    active_target: str,
    chip_model: str | None,
    library_type: str | None,
    ioc_rel_path: str | None,
    svd_path: str | None,
    recommended_writable_dirs: list[str],
    recommended_guarded_dirs: list[str],
) -> dict:
    """构建符合规范 schema 的配置初稿（内存 dict，不落盘）。

    write_policy 默认值：
    - readonly_blacklist：只保留 path_guard 系统硬编码黑名单（拦截不受配置影响），
      配置里写出来仅作展示与人工维护入口；
    - readonly_extensions：系统默认四类 Keil 文件后缀。
    """
    return {
        "schema_version": "1.0",
        "project": {
            "name": _safe_project_name(project_root),
            "root_dir": str(Path(project_root).resolve()).replace("\\", "/"),
            "adapter": "keil_stm32",
            "uvprojx_path": uvprojx_rel_path.replace("\\", "/"),
            "active_target": active_target,
            "library_type": library_type,
            "ioc_path": (ioc_rel_path.replace("\\", "/") if ioc_rel_path else None),
            "chip_model": chip_model,
            "svd_path": (str(svd_path).replace("\\", "/") if svd_path else None),
            # M2 run_keil_build 的前置配置：init 阶段不做 Keil 安装位置自动探测，
            # 初稿一律置 None 占位，由用户在确认落盘前/后手工补 UV4.exe 绝对路径
            "keil_uv4_path": None,
        },
        "write_policy": {
            "writable_dirs": sorted(recommended_writable_dirs),
            "guarded_user_code_dirs": sorted(recommended_guarded_dirs),
            "readonly_blacklist": list(SYSTEM_BLACKLIST_DISPLAY),
            "readonly_extensions": [".ioc", ".uvprojx", ".uvoptx", ".uvguix", "*.bak"],
        },
    }


def draft_to_yaml(draft: dict) -> str:
    """初稿 dict → YAML 文本（preview 用）。"""
    return yaml.safe_dump(draft, allow_unicode=True, sort_keys=False,
                          default_flow_style=False, width=100)


def save_profile(project_root: str | Path, draft: dict, *, overwrite: bool = False) -> Path:
    """落盘配置初稿。默认绝不覆盖已存在文件；overwrite=True 也要求文件确实存在时
    由调用方（未来的确认落盘工具）先行备份。

    M1 的三个只读工具不调用本函数。
    """
    pp = profile_path(project_root)
    if pp.exists() and not overwrite:
        raise ProfileError(
            "PROFILE_EXISTS",
            f"{pp} 已存在，拒绝覆盖；确认需覆盖时由用户显式执行",
        )
    errs = validate_profile(draft, project_root)
    if errs:
        raise ProfileError("PROFILE_INVALID", "初稿校验未通过: " + "; ".join(errs))
    pp.write_text(draft_to_yaml(draft), encoding="utf-8", newline="\n")
    return pp


def _norm_dir_entry(entry) -> str:
    """归一化目录条目用于去重比对：反斜杠转正斜杠、去首尾斜杠、转小写。

    与 path_guard._norm_entry 同口径，但本模块不依赖 path_guard（保持核心
    存储模块的独立可测性），故在本地实现一份等价逻辑。
    """
    e = str(entry).strip().replace("\\", "/")
    return e.strip("/").lower()


def update_writable_dirs(
    project_root: str | Path,
    *,
    add: list[str] = (),
    remove: list[str] = (),
    profile_file: str | Path | None = None,
) -> Profile:
    """读取已存在配置，仅修改 write_policy.writable_dirs 字段并写回同一文件。

    与 save_profile 的语义区别：save_profile 面向"保存一份全新草稿，默认拒绝
    覆盖已存在文件"；本函数面向"读取已存在配置、只改 writable_dirs 一个字段、
    写回同一路径"的场景——文件已存在是预期，写回即覆盖（调用方须已先完成
    路径守卫与互斥校验，本函数只负责序列化、校验与落盘）。

    参数：
      add    追加进 writable_dirs 的条目（去重：已在列表中的不重复添加，新条目
             追加在末尾，保持既有顺序）。
      remove 从 writable_dirs 移除的条目（不触碰磁盘目录，纯取消登记）。
      add 与 remove 在同一份配置上依次生效（先 remove 后 add），同一轮内
      同项先移除后追加等于不变化。

    已知限制（如实说明，不为保留注释引入新依赖）：使用 PyYAML
    safe_load / safe_dump 往返，YAML 注释与行内注释会丢失，key 顺序保留但
    整体格式重排（缩进/换行按 safe_dump 默认）。配置中 schema 之外的普通
    dict 字段（如 _verification_notes）会作为普通键被完整保留；多行字符串
    以块标量重写，内容不变。

    抛 ProfileError：
      PROFILE_MISSING   配置不存在（提示先运行 init_project_profile 并落盘）
      PROFILE_INVALID   YAML 非法 / 缺必填字段 / 修改后仍非法
    """
    pp = Path(profile_file) if profile_file else profile_path(project_root)
    if not pp.is_file():
        raise ProfileError(
            "PROFILE_MISSING",
            f"工程根下未找到 {PROFILE_FILENAME}（{pp}）；"
            "请先运行 init_project_profile 生成初稿，经用户确认后落盘",
        )
    try:
        data = yaml.safe_load(pp.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ProfileError("PROFILE_INVALID", f"{PROFILE_FILENAME} YAML 解析失败: {e}") from e

    errs = validate_profile(data, project_root)
    if errs:
        raise ProfileError("PROFILE_INVALID",
                           f"{PROFILE_FILENAME} 校验未通过: " + "; ".join(errs))

    wp = data["write_policy"]
    current = [str(x) for x in wp["writable_dirs"]]

    # 先移除（在追加前生效，避免同轮内 add/remove 同项的相互抵消歧义）
    if remove:
        rm = {_norm_dir_entry(r) for r in remove}
        current = [d for d in current if _norm_dir_entry(d) not in rm]

    # 追加去重
    existing = {_norm_dir_entry(d) for d in current}
    for d in add:
        nd = _norm_dir_entry(d)
        if nd and nd not in existing:
            current.append(d)
            existing.add(nd)

    wp["writable_dirs"] = current

    # 修改后整体复验（复用 validate_profile，确认仍符合 schema）
    errs2 = validate_profile(data, project_root)
    if errs2:
        raise ProfileError("PROFILE_INVALID",
                           f"修改后 {PROFILE_FILENAME} 校验未通过: " + "; ".join(errs2))

    pp.write_text(draft_to_yaml(data), encoding="utf-8", newline="\n")
    # 写回后重新加载，保证返回的 Profile 与磁盘文件一致
    return load_profile(project_root, pp)
