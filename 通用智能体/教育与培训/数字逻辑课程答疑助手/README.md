# 数字逻辑课程答疑助手

「数字逻辑课程答疑助手」是基于 Nexent 搭建的中文课程助教。它面向学习数字逻辑的学生，支持布尔代数、卡诺图、补码、组合逻辑、触发器、时序电路、有限状态机和 Verilog HDL 等课程主题。

助手从「数字逻辑课程库」检索课件和实验指导，结合实际命中的讲义解释原理。`digital-logic-tutor` Skill 规定检索、计算和引用来源的流程。涉及组合逻辑计算时，MCP 服务 `digital-logic` 提供两个工具。

| 工具                | 用途                                                         |
| ------------------- | ------------------------------------------------------------ |
| `truth_table`       | 按指定变量顺序生成真值表，给出输出为 1 的最小项编号          |
| `check_equivalence` | 逐行比较两个逻辑表达式，发现不等价时给出一组反例和两边的输出 |

两个工具每次可处理最多 6 个布尔变量，支持常量 `0`、`1`、括号和非、与、异或、或运算，分别用 `~`、`&`、`^` 和 `|` 表示。变量顺序从最高位到最低位。

## 交付文件

```text
数字逻辑课程答疑助手/
├── README.md
├── szlj_helper.zip
├── mcp/
│   └── digital_logic_mcp.py
└── 知识库/
    └── 43 份 PDF 和 1 份 DOCX
```

`szlj_helper.zip` 是可直接导入 Nexent 的原生导出包，内含 `agent.json` 与 `skills/digital-logic-tutor.zip`。MCP 源码和课程原件随交付目录提供，部署时启动 MCP 服务，并用课程原件在目标环境重建知识库。 [Nexent 导出与导入说明](https://modelengine-group.github.io/nexent/zh/integration/integration-out/agents-export.html)

## 部署

以下步骤以 Nexent v2.5.1 和 Windows PowerShell 为例。准备一个能创建知识库、登记 MCP 服务和导入智能体的 Nexent 账号，以及 Python 3.10 或更高版本。

### 1. 配置模型

在目标 Nexent 的「模型配置」中添加并验证下列两项，API Key 填写目标环境所使用的服务商凭据。 [Nexent 模型配置](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/model-configuration.html)

| 类型         | 模型配置                                                     |
| ------------ | ------------------------------------------------------------ |
| 大语言模型   | 导出包使用显示名 `DeepSeek-V4.1-Flash-1017`。使用 DeepSeek 官方 API 时，模型名称填 `deepseek-flash`，模型 URL 填 `https://api.deepseek.com` |
| 文本向量模型 | 使用硅基流动时，模型名称填 `BAAI/bge-m3`，模型 URL 填 `https://api.siliconflow.cn/v1/embeddings`，显示名可填 `bge-m3` |

### 2. 建立课程知识库

在「知识库配置」中创建 `数字逻辑课程库`，选择 `bge-m3` 作为文本向量模型。上传 `知识库/` 中的 44 个文件，等文件处理状态显示「已就绪」。Nexent 会根据这些原件生成分片和向量索引。 [Nexent 知识库配置](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/knowledge-configuration.html)

### 3. 启动和登记 MCP 服务

在交付文件夹根目录打开 PowerShell，运行以下命令。服务启动后保持终端运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "mcp>=1.28,<2"
.\.venv\Scripts\python.exe .\mcp\digital_logic_mcp.py
```

在「资源仓库 → MCP 仓库 → 我的 MCP」添加服务器，名称填 `digital-logic`，传输地址使用端口 `8765` 和 SSE 路径 `/sse`。按后端所在的网络选择对应的 URL。 [Nexent MCP 服务接入](https://modelengine-group.github.io/nexent/zh/integration/integration-in/mcp.html)

| 部署环境                                                     | 服务器 URL                             | 自定义 HTTP Headers                    |
| ------------------------------------------------------------ | -------------------------------------- | -------------------------------------- |
| Nexent 后端和 MCP 都直接运行在同一系统                       | `http://127.0.0.1:8765/sse`            | 留空                                   |
| Nexent 在 Docker Desktop 容器中，MCP 在 Windows 宿主机       | `http://host.docker.internal:8765/sse` | 留空                                   |
| Nexent 在 WSL 2 NAT 内的 Docker 容器中，MCP 在 Windows 宿主机 | `http://<Windows 网关 IP>:8765/sse`    | `{"Host":"host.docker.internal:8765"}` |

WSL 2 NAT 环境可在 PowerShell 执行 `wsl -d Nexent -- ip -4 route show default`，使用输出中 `default via` 后面的 IP。若发行版名称不同，把命令中的 `Nexent` 替换为实际名称。Bearer Token 留空，选中目标智能体所属的用户组，然后保存。工具列表应出现 `truth_table` 和 `check_equivalence`。 [WSL 网络说明](https://learn.microsoft.com/en-us/windows/wsl/networking)

### 4. 导入并绑定资源

1. 打开「智能体配置 → 导入」，选择 `szlj_helper.zip`。
2. 打开导入的「数字逻辑课程答疑助手」，确认大语言模型选中了目标环境的 DeepSeek。进入「高级设置 → 知识库」，选中刚建好的 `数字逻辑课程库`。
3. 在「工具与技能」中确认已绑定 `digital-logic-tutor` Skill、`truth_table` 和 `check_equivalence`，并确认 `knowledge_base_search` 可用。若导入预览带出了原环境的 MCP URL，从目标环境中选择已登记的 `digital-logic`。
4. 点击「调试」保存草稿。验收通过后，如需通过「开始问答」使用，可在「发布属性」中设为主智能体，再发布。 [Nexent 智能体配置与调试](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/agent-configuration.html)

## 验收

在新调试会话中发送这道题。

> 请根据课程讲义解释二选一数据选择器。设 S=0 时选 A，S=1 时选 B。按 S、A、B 的顺序列出 `F = (~S & A) | (S & B)` 的真值表，并验证它与 `G = (S | A) & (~S | B)` 是否等价。本题检索一次课程库，两个 MCP 工具各调用一次，附一条实际命中的讲义来源。

预期得到 8 行真值表、最小项 `Σm(2,3,5,7)`、两式等价的结论，以及可核对的讲义来源。在运行过程里检查 Skill 加载、`knowledge_base_search` 检索和两个 MCP 工具的调用。