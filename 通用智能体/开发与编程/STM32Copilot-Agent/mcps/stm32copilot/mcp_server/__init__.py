"""STM32Copilot MCP 工具层。

M1 阶段只读工具：init_project_profile / list_project_structure / read_source。
所有工具遵守：纯只读、不递归全量扫描发现源码、路径操作经 path_guard 统一校验。
"""
