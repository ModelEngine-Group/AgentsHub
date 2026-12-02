# -*- coding: utf-8 -*-
"""MCP 工具注册表。

每个工具模块暴露纯函数形式的工具实现；本模块汇总 schema 与 handler，
供 MCP 服务器壳（Nexent 装配层）统一注册与分发。

用法：
    from mcp_server.tools import dispatch, TOOL_REGISTRY
    result = dispatch("read_source", {"project_root": ..., "rel_path": ..., ...})
"""

from __future__ import annotations

from . import (
    build_fix_loop,
    diagnostics,
    doc_fallback,
    hardware_info,
    keil_project_editor,
    project_read,
    safe_editor,
    workspace_mgr,
)

TOOL_REGISTRY: dict[str, dict] = {
    "init_project_profile": {
        "handler": workspace_mgr.init_project_profile,
        "schema": workspace_mgr.TOOL_SCHEMA,
        "description": workspace_mgr.TOOL_DESCRIPTION,
        "readonly": True,
    },
    "manage_workspace_dirs": {
        "handler": workspace_mgr.manage_workspace_dirs,
        "schema": workspace_mgr.MANAGE_WORKSPACE_DIRS_SCHEMA,
        "description": workspace_mgr.MANAGE_WORKSPACE_DIRS_DESCRIPTION,
        "readonly": False,  # create_confirmed/add_existing/remove 写盘（其余分支只读）
    },
    "list_project_structure": {
        "handler": project_read.list_project_structure,
        "schema": project_read.LIST_STRUCTURE_SCHEMA,
        "description": project_read.LIST_STRUCTURE_DESCRIPTION,
        "readonly": True,
    },
    "read_source": {
        "handler": project_read.read_source,
        "schema": project_read.READ_SOURCE_SCHEMA,
        "description": project_read.READ_SOURCE_DESCRIPTION,
        "readonly": True,
    },
    "get_symbol": {
        "handler": project_read.get_symbol,
        "schema": project_read.GET_SYMBOL_SCHEMA,
        "description": project_read.GET_SYMBOL_DESCRIPTION,
        "readonly": True,
    },
    "inspect_hardware_config": {
        "handler": hardware_info.inspect_hardware_config,
        "schema": hardware_info.INSPECT_HARDWARE_SCHEMA,
        "description": hardware_info.INSPECT_HARDWARE_DESCRIPTION,
        "readonly": True,
    },
    "query_svd": {
        "handler": hardware_info.query_svd,
        "schema": hardware_info.QUERY_SVD_SCHEMA,
        "description": hardware_info.QUERY_SVD_DESCRIPTION,
        "readonly": True,
    },
    "calc_embedded_math": {
        "handler": hardware_info.calc_embedded_math,
        "schema": hardware_info.CALC_MATH_SCHEMA,
        "description": hardware_info.CALC_MATH_DESCRIPTION,
        "readonly": True,
    },
    "read_build_log": {
        "handler": diagnostics.read_build_log,
        "schema": diagnostics.READ_BUILD_LOG_SCHEMA,
        "description": diagnostics.READ_BUILD_LOG_DESCRIPTION,
        "readonly": True,
    },
    "check_static_rules": {
        "handler": diagnostics.check_static_rules,
        "schema": diagnostics.CHECK_STATIC_RULES_SCHEMA,
        "description": diagnostics.CHECK_STATIC_RULES_DESCRIPTION,
        "readonly": True,
    },
    "run_keil_build": {
        "handler": diagnostics.run_keil_build,
        "schema": diagnostics.RUN_KEIL_BUILD_SCHEMA,
        "description": diagnostics.RUN_KEIL_BUILD_DESCRIPTION,
        "readonly": False,  # M2 首个真实副作用工具：触发 UV4 构建（产物刷新 + 新增时间戳日志）
    },
    "start_fix_loop": {
        "handler": build_fix_loop.start_fix_loop,
        "schema": build_fix_loop.START_FIX_LOOP_SCHEMA,
        "description": build_fix_loop.START_FIX_LOOP_DESCRIPTION,
        "readonly": False,  # 触发真实构建（产物刷新 + 新增时间戳日志），同 run_keil_build
    },
    "continue_fix_loop": {
        "handler": build_fix_loop.continue_fix_loop,
        "schema": build_fix_loop.CONTINUE_FIX_LOOP_SCHEMA,
        "description": build_fix_loop.CONTINUE_FIX_LOOP_DESCRIPTION,
        "readonly": False,  # 每次继续触发一次真实构建，同上
    },
    "plan_source_edit": {
        "handler": safe_editor.plan_source_edit,
        "schema": safe_editor.PLAN_SOURCE_EDIT_SCHEMA,
        "description": safe_editor.PLAN_SOURCE_EDIT_DESCRIPTION,
        "readonly": True,  # 纯只读内存计算，绝不写盘
    },
    "apply_source_edit": {
        "handler": safe_editor.apply_source_edit,
        "schema": safe_editor.APPLY_SOURCE_EDIT_SCHEMA,
        "description": safe_editor.APPLY_SOURCE_EDIT_DESCRIPTION,
        "readonly": False,  # M1 全组唯一真正写盘的入口（先备份后写入）
    },
    "rollback_source_edit": {
        "handler": safe_editor.rollback_source_edit,
        "schema": safe_editor.ROLLBACK_SOURCE_EDIT_SCHEMA,
        "description": safe_editor.ROLLBACK_SOURCE_EDIT_DESCRIPTION,
        "readonly": False,  # 写盘（还原备份内容）
    },
    "plan_register_keil_source": {
        "handler": keil_project_editor.plan_register_keil_source,
        "schema": keil_project_editor.PLAN_REGISTER_KEIL_SOURCE_SCHEMA,
        "description": keil_project_editor.PLAN_REGISTER_KEIL_SOURCE_DESCRIPTION,
        "readonly": True,  # 纯只读内存计算（字节级预演），绝不写盘
    },
    "apply_register_keil_source": {
        "handler": keil_project_editor.apply_register_keil_source,
        "schema": keil_project_editor.APPLY_REGISTER_KEIL_SOURCE_SCHEMA,
        "description": keil_project_editor.APPLY_REGISTER_KEIL_SOURCE_DESCRIPTION,
        "readonly": False,  # M2 第二个写盘入口：登记 .uvprojx（先备份后写入）
    },
    "search_official_docs": {
        "handler": doc_fallback.search_official_docs,
        "schema": doc_fallback.SEARCH_DOCS_SCHEMA,
        "description": doc_fallback.SEARCH_DOCS_DESCRIPTION,
        "readonly": True,
    },
}


def dispatch(tool_name: str, arguments: dict) -> dict:
    """按名分发工具调用；未知工具返回结构化错误。"""
    entry = TOOL_REGISTRY.get(tool_name)
    if entry is None:
        return {"ok": False, "error_code": "UNKNOWN_TOOL",
                "reason": f"未知工具 {tool_name!r}；可用: {sorted(TOOL_REGISTRY)}"}
    try:
        return entry["handler"](**(arguments or {}))
    except TypeError as e:
        return {"ok": False, "error_code": "BAD_ARGUMENTS",
                "reason": f"参数不匹配: {e}"}
