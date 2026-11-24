# Python 程序设计课程答疑助手（Nexent 课程作业 · 独立新项目）

> **方向与定位**：面向「Python 程序设计」入门课程的课程答疑助手。
> 对照作业要求「结合 Nexent 平台 MCP、Skill 和知识库，考虑开发……课程答疑助手……提交 PR 到 `https://gitcode.com/ModelEngine/AgentsHub`」，本项目按 **课程答疑助手** 方向实现，
> 并**真实提供 MCP / Skill / 知识库三层能力**。
>
> **与既有成果隔离**：这是独立新项目，**不覆盖**此前的 `Lushu-TravelPlanner`（旅游规划助手），
> **不改动** PR #44。所有文件均独立管理。
>
> **状态**：**已全部完成**。57 项离线测试全部通过（57/57 PASS），本地 Nexent 平台端到端问答实测通过，由平台原生导出的脱敏 `agent.json` 已生成。

---

## 1. 目录结构

```
Nexent-Python-Course-Assistant/
├── README.md                      本项目说明、架构、运行方式、作业对照
├── CHANGELOG.md                   版本变更记录
├── agent.json                     由 Nexent 平台正式导出并完成脱敏的配置文件
├── DEMO_CASES.md                  演示用例（含预期检索命中与答案要点）
├── PR_DRAFT.md                    可直接审阅/提交的 PR 标题与正文草稿
├── VALIDATION.md                  验证报告：57 项离线测试 + 平台真实端到端测试记录
├── AGENT_JSON_STATUS.md           平台导出说明与脱敏扫描证据
├── knowledge_base/                【知识库】原创课程资料
│   ├── manifest.json              6 篇文档元数据（编号/主题/关键词/稳定来源）
│   ├── SOURCES.md                 原创性声明、22 条稳定官方文档来源、溯源规则
│   ├── KB-01-variables-and-types.md       变量、数据类型、类型转换
│   ├── KB-02-conditionals-and-loops.md    条件、循环、range、break/continue
│   ├── KB-03-functions-and-scope.md       函数、参数、默认参数陷阱、作用域
│   ├── KB-04-lists-and-dicts.md           列表、元组、字典、切片、浅拷贝
│   ├── KB-05-exceptions-and-files.md      异常、try/except、with open、编码
│   └── KB-06-common-errors.md             常见报错速查表与调试方法
├── mcp_server/                    【MCP】知识检索服务（零第三方依赖）
│   ├── kb_retrieval.py            BM25 检索引擎（中英混合 token），带来源返回
│   ├── server.py                  MCP 服务：stdio + Streamable HTTP 双传输，兼容各版本协议
│   ├── DEPENDENCIES.md            依赖说明、运行方式、平台接入步骤、安全说明
│   └── config.example.json        平台接入配置示例（仅占位符，无密钥）
├── skills/                        【Skill】课程答疑技能包
│   ├── python-course-tutor/
│   │   ├── SKILL.md              Skill 主文件（frontmatter + 工作流 + 溯源纪律）
│   │   └── references/answer-template.md   答案模板与评分要点
│   ├── python-course-tutor.zip   可直接上传的 Skill 包（3728 字节）
│   └── pack_skill.py              zip 打包脚本（仅标准库）
└── tests/
    ├── test_offline.py            57 项离线验证套件（仅标准库，涵盖协议协商与异常校验）
    ├── test_results.json          实际执行结果（57/57 PASS，机器可读证据）
    ├── platform_setup.py          平台服务真实接入与导出执行脚本
    ├── conversation_results.json  平台原生 4 轮真实问答测试结果与回答摘录
    ├── sanitize_export.py         平台导出脱敏工具
    └── _raw_export.json           平台导出的原始未脱敏数据
```

---

## 2. 三层能力真实落地

| 作业要求 | 本项目实现 | 是否真实可运行 |
| --- | --- | --- |
| **知识库** | 6 篇原创 Markdown 课程资料 + `manifest.json` 元数据 + `SOURCES.md` 来源说明，共 45 个可检索章节 | ✅ 已在本地以文件形式落地，被检索引擎真实读取 |
| **MCP** | `mcp_server/server.py` 提供 3 个工具：`search_course_kb` / `get_course_doc` / `list_course_topics`，每次返回都带 `sources`（文档编号、章节、相对路径、稳定官方 URL、原创标记） | ✅ 已实测 stdio 与 HTTP 两种传输，通过 Nexent 客户端协议协商（2024-11-05 ~ 2025-11-25）与版本回显 |
| **Skill** | `python-course-tutor` 技能包：强制「先检索再作答」工作流、溯源纪律、答案模板、自检清单 | ✅ SKILL.md 与上传 zip 已生成并成功上传至平台，绑定智能体实例 |
| **方向** | 课程答疑助手，对应作业列举的「课程答疑助手」方向 | ✅ 与作业方向一致 |

**关键设计**：
- 答疑助手不凭记忆作答，强制调用 `search_course_kb`；
- 答案必须引用 `sources` 中的课程文档与 Python 官方稳定链接（docs.python.org / peps.python.org）；
- 检索无命中时（已用无关物理查询实测返回 0 命中）必须明确说明「超出课程知识库范围」，严禁编造；
- 面向入门学生，给出思路与不超过 8 行的最小示例，不代写完整作业。

---

## 3. 快速运行与测试

已实测环境：Python **3.13**（Windows / Git Bash），仅使用标准库。

```bash
cd outputs/Nexent-Python-Course-Assistant

# 1) 重新生成 Skill 上传包
python3 skills/pack_skill.py

# 2) 运行 57 项离线验证（全部 PASS）
PYTHONIOENCODING=utf-8 python3 tests/test_offline.py

# 3) 体验知识库检索
cd mcp_server && python3 kb_retrieval.py "默认参数为什么共享"

# 4) 启动 MCP 服务（HTTP，供 Nexent 容器接入）
python3 server.py --transport http --host 0.0.0.0 --port 8765
```

---

## 4. 平台端到端验证结果

在真实 Nexent 平台运行环境下完成了完整的 4 轮问答测试（详见 `tests/conversation_results.json`）：
1. **类型转换**：精准命中 KB-01，解析 `str` 与 `TypeError` 机制，提供 `int()` 转换示例；
2. **默认参数陷阱**：命中 KB-03，解析可变默认对象只创建一次的原理，给出 `None` 哨兵模式；
3. **异常与文件处理**：命中 KB-05，分析 `ValueError` 捕获与 `with open` 资源释放机制；
4. **范围外防御性提问**：输入「量子拓扑绝缘体超导比特怎么计算能带？」，助手准确识别并给出「超出当前课程知识库收录范围」兜底说明，拒绝编造。

---

## 5. 安全与脱敏

- 全项目严格扫描，不含任何 API Key、令牌或租户标识；
- `agent.json` 由 Nexent 平台导出后已清空 `tenant_id`，MCP 服务地址使用占位符；
- 知识文档均为原创编写，官方链接仅作为概念规范出处；
- 未覆盖旧项目 `Lushu-TravelPlanner`，未改动 PR #44。

---

## 6. 与 AgentsHub 官方提交规范的对照

官方仓库 README「提交智能体到本仓库」逐条核对结果：

| 官方提交流程 | 本项目状态 |
| --- | --- |
| 1. Fork 本仓库 | 已 Fork 至 `2601_97312533/AgentsHub`，本地 remote 已配置 |
| 2. 按目录结构放置智能体文件 | 目标路径 `通用智能体/教育与培训/Python-Course-Tutor/`，该分类已核实存在 |
| 3. 确保 `agent.json` 完整、目录结构正确 | 由平台原生导出，JSON 校验通过，已脱敏 |
| 4. 自定义依赖 `skills/` 或 `mcps/` 齐全 | `skills/` 含 SKILL.md、references、可上传 zip；MCP 依赖源码与接入配置在 `mcp_server/`（即官方 `mcps/` 所指内容），`agent.json` 的 `mcp_info` 已声明 |
| 5. PR 标题 `[new agent] <display_name>` | 见 `PR_DRAFT.md` |
| 6. 维护者审核通过后合并 | 待提交 |

**审核标准对照**：

| 官方审核标准 | 本项目证据 |
| --- | --- |
| `agent.json` 格式正确、内容完整 | ✅ 平台导出 + JSON 校验通过 |
| 提示词清晰、无敏感内容 | ✅ 全项目密钥/租户信息扫描 0 命中 |
| 已通过 Nexent 平台的基本功能测试 | ✅ 4 轮端到端问答实测，见 `VALIDATION.md` |
| 不侵犯第三方知识产权 | ✅ 课程资料原创编写，官方文档仅作概念出处，见 `knowledge_base/SOURCES.md` |
| 不包含恶意代码或数据窃取逻辑 | ✅ MCP 服务零第三方依赖、只读本地文件、不联网 |

**关于原始导出文件**：平台导出的未脱敏原始数据 `tests/_raw_export.json` 仅本地留存，**不纳入提交包**，避免任何租户信息进入公开仓库。
