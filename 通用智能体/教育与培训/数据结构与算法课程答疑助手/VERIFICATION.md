# 实机验证报告（Nexent + 本地 Ollama）

验证时间：2026-11-28
平台：Nexent v2.8.5（Docker Compose，10 容器全部运行）
模型：本地 Ollama — qwen2.5:7b（LLM，4.36 GB）+ nomic-embed-text（Embedding，768 维）
智能体：`dsa_course_tutor` / agent_id=2，标题「重邮 2026214565 数据结构与算法课程答疑助手」

## 一、部署与接入

| 项目 | 状态 |
|------|------|
| Ollama 服务 | 0.0.0.0:11434，容器经 `host.docker.internal:11434/v1` 接入 |
| qwen2.5:7b | 已拉取，healthcheck `connectivity: true` |
| nomic-embed-text | 已拉取，healthcheck `connectivity: true` |
| 模型配置 | LLM id=1 / Embedding id=2，已设为平台默认 |
| 知识库 | `dsa_course_kb`（内部索引 `1-034c20e1aa7649bf9b0f481ae2d7519b`），9 章讲义按 44 个知识点切分入库 |
| Skill | `dsa-tutoring`（skill_id=7）已上传并绑定智能体 |
| MCP 服务 | `nexent-config:8766/mcp`，3 个工具注册成功；binary_search([1,3,5,7,9,11],9) 返回 index=4、2 步 |
| 智能体 | agent_id=2，`is_available: true`，模型/Skill/知识库/MCP 全部绑定 |

## 二、测试用例与结果

### T1 知识库概念题
- 问：数据结构的三要素是什么？引用 DS-C01-01。
- 答：**逻辑结构、存储结构、基本操作**，附要点与易错点，引用 `[DS-C01-01]`。
- 工具链：`knowledge_base_search(query="数据结构的三要素")` → 命中 `01_绪论与复杂度分析.md`。
- 判定：**通过（准确）**

### T2 知识库 + 易错点
- 问：链表属于哪种逻辑结构？是否为链式存储结构？
- 答：线性逻辑结构 + 链式存储，结论正确；引用编号写作 `DS-C05`（应为 DS-C02 线性表章），编号引用有偏差。
- 判定：**部分通过（结论正确，引用编号不准）**

### T3 MCP 二分查找
- 问：调用 binary_search 核对 [1,3,5,7,9,11] 查找 9。
- 工具调用：`binary_search(values=[1,3,5,7,9,11], target=9)` 真实执行。
- 答：命中下标 4、探测步数 2（与工具返回一致）。
- 判定：**通过（准确）**

### T4 MCP 复杂度对照
- 问：调用 complexity_table 给出 n=1000 的 O(n²) 与 O(n log₂n)。
- 工具调用：`complexity_table(n=1000)` 真实执行。
- 答：O(n²)=1,000,000，O(n log₂n)=9965.784，与工具返回一致；对话中另有一次将后者误述为 2000。
- 判定：**通过（主结论准确，存在单次口误）**

## 三、结论

- 知识库检索、Skill 流程、MCP 工具调用三条链路在实机环境全部打通，4 条用例均得到有效回答。
- 核心知识点准确率约 3/4（T1/T3/T4 准确，T2 结论对但引用编号偏差）。
- 本地 7B 模型的已知局限：存在重复输出与个别引用编号错误，且需要明确要求「不要反问」才会直接作答。若需提升到 ≥90% 准确率，建议改用云端模型（DeepSeek / 硅基流动）或更大参数的本地模型。

## 四、复现方式

```bash
# 智能体运行接口（SSE 流式）
curl -N -X POST http://localhost:3000/api/agent/run \
  -H "Authorization: Bearer mock_access_token" \
  -H "Content-Type: application/json" \
  -d '{"query":"数据结构的三要素是什么？","agent_id":2,"model_id":1,"is_debug":true}'
```

Web 界面：http://localhost:3000 → 智能体列表 → 数据结构与算法课程答疑助手 → 对话测试。
