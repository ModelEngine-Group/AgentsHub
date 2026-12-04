# 数字逻辑课程答疑助手

这是一个基于 Nexent 的中文课程助教，面向学习数字逻辑和 Verilog HDL 的学生。它能结合课件解释布尔代数、卡诺图、组合逻辑、触发器、时序电路和有限状态机，也能按实验指导解释 Vivado 与 FPGA 的实验步骤。

| 组件                        | 用途                                                         |
| --------------------------- | ------------------------------------------------------------ |
| 数字逻辑课程库              | 检索课件和实验指导，在回答中引用实际命中的资料               |
| `digital-logic-tutor` Skill | 根据题型安排检索、分步讲解和计算验证                         |
| `digital-logic` MCP         | 用 `truth_table` 生成真值表和最小项，用 `check_equivalence` 检查等价性并给出反例 |

MCP 工具支持最多 6 个布尔变量。使用 `~` 表示非、`&` 表示与、`^` 表示异或、`|` 表示或，可输入括号和常量 `0`、`1`。指定变量顺序时，从最高位列到最低位。

## 交付文件

| 文件                             | 内容                                                         |
| -------------------------------- | ------------------------------------------------------------ |
| `szlj_helper.zip`                | Nexent 导出包，包含智能体配置和自定义 Skill，优先用此文件导入 |
| `agent.json`                     | 导出包内的同一份独立智能体配置                               |
| `skills/digital-logic-tutor.zip` | 同一份独立 Skill 包，可在 Skill 仓库单独安装                 |
| `mcps/digital_logic_mcp.py`      | 可运行的 MCP 服务源码。本地交付目录中的对应路径是 `mcps/digital_logic_mcp.py` |
| `知识库/`                        | 知识库源文件，共 43 份 PDF 和 1 份 DOCX，用于在目标 Nexent 重新建立索引 |

## 部署

以下步骤以 Nexent v2.5.1 和 Windows PowerShell 为例。准备一个能配置模型、知识库和 MCP 服务的 Nexent 实例、两家模型服务的 API Key，以及 Python 3.10 或更新版本。

### 1. 配置模型

在「智能体开发 → 模型配置」中添加模型、填写对应服务商的 API Key 并验证连通性。[Nexent 模型配置](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/model-configuration.html) · [DeepSeek API 文档](https://api-docs.deepseek.com/zh-cn/) · [硅基流动 API 指南](https://docs.siliconflow.cn/docs/userguide/quickstart)

| 模型类型     | 模型名称         | 模型 URL                                   | 显示名称示例               |
| ------------ | ---------------- | ------------------------------------------ | -------------------------- |
| 大语言模型   | `deepseek-flash` | `https://api.deepseek.com`                 | `DeepSeek-V4.1-Flash-1017` |
| 文本向量模型 | `BAAI/bge-m3`    | `https://api.siliconflow.cn/v1/embeddings` | `bge-m3`                   |

### 2. 重建课程知识库

在「智能体开发 → 知识库配置」创建「数字逻辑课程库」，选择 `bge-m3` 作为文本向量模型，上传 `知识库/` 中的课程文件。处理完毕后，检查文档状态为「已就绪」，并用「分片详情」确认课件文本已提取。部署到新环境时，由目标 Nexent 为这些源文件生成分片和向量索引。[Nexent 知识库配置](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/knowledge-configuration.html)

### 3. 启动并登记 MCP 服务

在交付目录根目录打开 PowerShell，执行以下命令。保留运行服务的窗口。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "mcp>=1.28,<2"

$mcpScript = '.\mcps\digital_logic_mcp.py'
if (-not (Test-Path -LiteralPath $mcpScript -PathType Leaf)) {
    $mcpScript = '.\mcp\digital_logic_mcp.py'
}
.\.venv\Scripts\python.exe $mcpScript
```

打开「资源仓库 → MCP 仓库 → 添加 MCP 服务」，选择「添加 MCP 服务器」，名称填 `digital-logic`。按 Nexent 后端所在的网络配置服务器 URL，将服务分配给智能体所属的用户组。此服务的 Bearer Token 留空。[Nexent MCP 服务接入](https://modelengine-group.github.io/nexent/zh/integration/integration-in/mcp.html)

| Nexent 后端与 MCP 的部署方式                           | 服务器 URL                             | 自定义 HTTP Headers                    |
| ------------------------------------------------------ | -------------------------------------- | -------------------------------------- |
| 两个服务直接运行在同一系统                             | `http://127.0.0.1:8765/sse`            | 留空                                   |
| Nexent 在 Docker Desktop，MCP 在 Windows 宿主机        | `http://host.docker.internal:8765/sse` | 留空                                   |
| Nexent 在 WSL 2 NAT 内的 Docker，MCP 在 Windows 宿主机 | `http://<Windows 网关 IP>:8765/sse`    | `{"Host":"host.docker.internal:8765"}` |

WSL 2 NAT 环境可在相应的 Linux 发行版中执行 `ip -4 route show default`。用 `default via` 后的 IP 替换表中的 Windows 网关 IP。保存后刷新工具列表，确认出现 `truth_table` 和 `check_equivalence`。[WSL 网络说明](https://learn.microsoft.com/zh-cn/windows/wsl/networking)

### 4. 导入并绑定智能体

1. 在「智能体配置 → 导入」上传 `szlj_helper.zip`。如果使用独立的 `agent.json` 导入，先在「Skill 仓库」安装 `skills/digital-logic-tutor.zip`。
2. 打开导入的智能体，在「模型与提示词」选中目标环境的 DeepSeek，在「高级设置 → 知识库」选中「数字逻辑课程库」并核对访问权限。
3. 在「工具与技能」选中 `digital-logic-tutor` 及 `digital-logic` 的两个工具。如果导入配置带出了原环境的 MCP 地址，将工具重新绑定到上一步登记的服务。
4. 点击「调试」验证。通过后点击「发布」。需要在「开始问答」中作为默认助手使用时，可在「发布属性」将其设为主智能体。[Nexent 智能体导入](https://modelengine-group.github.io/nexent/zh/integration/integration-out/agents-export.html) · [配置与调试](https://modelengine-group.github.io/nexent/zh/user-guide/agent-development/agent-configuration.html)

## 调试验收

在新调试会话发出下面的测试问题。

> 请按课程讲义解释二选一数据选择器。设 S=0 时选择 A，S=1 时选择 B。按 S、A、B 的顺序列出 `F = (~S & A) | (S & B)` 的真值表，检查它与 `G = (S | A) & (~S | B)` 是否等价，并附上实际命中的讲义来源。

预期真值表有 8 行，最小项为 `Σm(2, 3, 5, 7)`，两式等价。查看调试过程，确认助手检索了课程库，并实际调用了 `truth_table` 和 `check_equivalence`。

可再问「`A ^ B` 与 `A | B` 等价吗？」预期返回不等价，并给出 `A=1, B=1` 的反例。

如果调试提示上下文超预算，在新会话中重试单道题，并减少单轮检索次数或检索返回的分片数。如果 MCP 连接失败，先核对服务窗口、`/sse` 路径和 Nexent 后端到 8765 端口的连通性。