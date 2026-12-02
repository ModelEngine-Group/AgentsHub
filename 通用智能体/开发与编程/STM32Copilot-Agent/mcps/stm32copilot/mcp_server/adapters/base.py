# -*- coding: utf-8 -*-
"""ProjectAdapter 抽象基类（工程适配插槽）。

规范第六节约定的 5 个核心方法：
  detect() / parse_build_targets() / get_hardware_config() /
  parse_build_log() / get_sync_instructions()

M1 阶段仅实现 keil_stm32；其中 get_hardware_config / parse_build_log /
get_sync_instructions 分别服务于 inspect_hardware_config / read_build_log /
plan_source_edit 等后续工具，本阶段保持 NotImplementedError，先冻结接口形状。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

# Keil uvprojx <FileType> 数值 → 名称
FILE_TYPE_NAMES = {
    1: "C",
    2: "ASM",
    3: "OBJECT",
    4: "LIBRARY",
    5: "TEXT_DOC",
    8: "CPP",
}


@dataclass
class SourceFile:
    """编译清单中的一个文件条目（全部为解析 .uvprojx 所得，绝非目录扫描所得）。"""

    group: str          # 所属 Group 名（如 "Application/User/Core"）
    name: str           # <FileName> 原文
    file_type: int      # <FileType> 数值
    rel_path: str       # 相对工程根的路径（正斜杠）；越出工程根时以 "../" 开头
    file_type_name: str = ""

    def __post_init__(self):
        if not self.file_type_name:
            self.file_type_name = FILE_TYPE_NAMES.get(self.file_type, f"UNKNOWN({self.file_type})")


@dataclass
class BuildTarget:
    """一个编译 Target 的完整解析结果。"""

    name: str
    device: str = ""
    vendor: str = ""
    include_paths: list[str] = field(default_factory=list)   # 相对工程根（正斜杠）
    defines: list[str] = field(default_factory=list)         # 全局预定义宏
    groups: list[dict] = field(default_factory=list)         # [{"name": str, "files": [SourceFile]}]
    warnings: list[str] = field(default_factory=list)

    def iter_files(self):
        for g in self.groups:
            for f in g["files"]:
                yield g["name"], f


@dataclass
class AdapterInfo:
    """detect() 的探测结果。"""

    supported: bool
    evidence: str = ""       # 判定依据（如找到的 .uvprojx 相对路径）
    candidates: list[str] = field(default_factory=list)


class ProjectAdapter(ABC):
    """适配器统一接口。所有路径对外一律相对工程根、正斜杠。"""

    @classmethod
    @abstractmethod
    def detect(cls, project_root: str) -> AdapterInfo:
        """探测 project_root 是否为本适配器可服务的工程类型。"""

    @abstractmethod
    def parse_build_targets(self) -> list[BuildTarget]:
        """解析全部编译 Target（文件清单只来自构建配置文件，不做目录扫描）。"""

    @abstractmethod
    def get_hardware_config(self) -> dict:
        """（M1 后续工具）硬件配置：时钟 / 引脚 / 外设模式等。"""

    @abstractmethod
    def parse_build_log(self, log_path: str) -> dict:
        """（M1 后续工具）构建日志解析。"""

    @abstractmethod
    def get_sync_instructions(self) -> str:
        """（M1 后续工具）向 Keil 手动挂接新文件的同步操作说明。"""
