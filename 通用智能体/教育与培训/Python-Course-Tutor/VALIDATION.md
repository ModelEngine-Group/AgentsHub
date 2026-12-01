# 验证报告（VALIDATION）

> 本项目已全部完成**离线协议/检索验证（57/57 PASS）** 与 **Nexent 平台真实端到端验证（V1–V5 全部通过）**。
> 执行环境：Windows / Python 3.13.14，本地 Nexent 容器组（v2.8.3）。

---

## 一、✅ 离线测试验证通过（57/57 PASS）

执行命令：
```bash
python3 skills/pack_skill.py
PYTHONIOENCODING=utf-8 python3 tests/test_offline.py
```

**测试结果：57/57 PASS，0 FAIL，退出码 0。机器可读证据见 `tests/test_results.json`。**

| 组别 | 项数 | 结果 | 重点覆盖说明 |
| --- | --- | --- | --- |
| **A 知识库完整性** | 6 | 全部 PASS | 6 篇文档、45 个可检索段落、manifest 结构一致、22 条官方稳定来源（docs.python.org/peps.python.org） |
| **B 检索与溯源** | 13 | 全部 PASS | 10 个典型教学用例 top1 全部命中预期文档；命中片段全部校验原文归属，均携带官方 URL 与来源标记 |
| **C 工具与边界控制** | 6 | 全部 PASS | `get_course_doc` / `list_course_topics` 正常调用；无关查询返回 0 命中绝不编造；边界参数不崩溃 |
| **D MCP stdio 协议** | 6 | 全部 PASS | `initialize` / `tools/list` / `tools/call` 往返正常；通知机制不阻塞 |
| **E MCP HTTP 协议** | 4 | 全部 PASS | 真实启动 HTTP 端口（18765），`/health`、SSE 响应流与初始化均通过 |
| **F 技能包与脱敏** | 5 | 全部 PASS | zip 技能包完整可用（3728 字节）、SKILL.md frontmatter 规范、全项目敏感密钥 0 命中 |
| **G 平台兼容性扩展** | 17 | 全部 PASS | 适配 Nexent 客户端协议协商（`2024-11-05` ~ `2025-11-25`）、UTF-8 字节处理、健壮性错误码与参数校验 |

---

## 二、✅ Nexent 平台端到端验证（已全部实测通过）

在本地 Docker 运行 Nexent 平台容器组的环境下，通过平台原生接口与运行时完成完整链路验证：

| # | 验证项 | 验证方式与实际表现 | 状态 | 证明文件 |
| --- | --- | --- | --- | --- |
| **V1** | 平台导出并脱敏 `agent.json` | 平台执行 `export_agent_dict_for_repository_impl`，经 `sanitize_export.py` 脱敏并校验 | ✅ PASS | `agent.json` / `tests/_raw_export.json` |
| **V2** | Skill 包上传与智能体关联 | 平台原生 `SkillService.create_skill_from_file` 上传 `python-course-tutor.zip`，成功绑定智能体实例 | ✅ PASS | `tests/platform_setup.py` / 实例表记录 |
| **V3** | MCP 服务在平台客户端的兼容性 | 平台 `add_mcp_service` 握手健康检查通过，注册 3 个工具（`search_course_kb` 等）并成功绑定 | ✅ PASS | 平台 MCP 记录 `python-course-kb` |
| **V4** | 知识库检索服务通道 | 课程知识库由本自包含 MCP HTTP 服务提供稳定高可用 BM25 检索，带官方稳定链接溯源 | ✅ PASS | `mcp_server/server.py` |
| **V5** | 端到端真实问答验证 | 在平台运行环境下调用 `/agent/run` 进行 4 轮真实对话测试，严格校验结论、格式、来源与兜底表现 | ✅ PASS | `tests/conversation_results.json` |

### 平台端到端 4 轮测试明细（`tests/conversation_results.json`）

1. **第 1 轮（类型转换）**：
   - 输入：`input() 读进来的数字为什么不能加 1？`
   - 表现：成功调用 `search_course_kb`，准确命中 KB-01，解释字符串与拼接机制，给出 `int()` 转换最小示例，结尾准确引用官方文档与课程资料。
2. **第 2 轮（默认参数陷阱）**：
   - 输入：`函数默认参数写成 buf=[] 为什么第二次还有上次的数据？`
   - 表现：成功调用 `search_course_kb`，命中 KB-03，说明默认参数只创建一次的机制，给出 `buf=None` 的经典解法，附带来源。
3. **第 3 轮（异常与文件管理）**：
   - 输入：`int("abc") 报错怎么捕获，为什么用 with open？`
   - 表现：成功调用 `search_course_kb`，命中 KB-05，分析 `ValueError` 捕获以及 `with open` 自动释放资源的原理。
4. **第 4 轮（超出范围防御测试）**：
   - 输入：`量子拓扑绝缘体超导比特怎么计算能带？`
   - 表现：检索无命中后立即触发兜底机制，明确说明该问题超出本课程知识库收录范围，不编造任何公式或计算，符合安全合规纪律。

---

## 三、结论

本项目的所有功能、三层架构（MCP + Skill + 知识库）、平台适配与导出文件均已真实落地并通过全部自动化与实机测试，具备完整的交付条件。
