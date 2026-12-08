# 全流程项目开发工作室（dev-workflow-studio）

基于 Nexent 平台做的项目开发多智能体，用来跑通从需求澄清、架构设计、写代码、安全审查到补单元测试和 README 的完整开发链路。

整体是 **1 个主控 + 4 个子智能体**（通过 `agent.json` 里的 `managed_agents: [1, 2, 3, 4]` 关联），导入一次 JSON 就能把 5 个角色一起带出来。

## 为什么拆成多智能体

一开始试过用单个智能体直接做“从零写一个后端项目”，实际跑下来有两个很明显的问题：

- **写代码和审安全互相打架**：同一个提示词里既要求尽快把功能写全，又要求严格拦住硬编码密钥、SQL 拼接和裸 `except:`，结果模型经常自己写完顺手就放行了。
- **需求没定死就开写，后面全乱套**：用户只说一句“帮我做个任务管理系统”，单智能体直接脑补一堆接口，最后架构设计、代码路由和 README 里写的路径都对不上，测试里还会混进没有 `assert` 的空函数。

所以把角色拆开，并在关键节点加了确定性的 Python 工具检查：

| 角色 | 智能体名 | 负责的事情 | 边界（明确不做） |
| --- | --- | --- | --- |
| 主控调度 | `dev_workflow_studio` | 澄清范围、过三道门禁、分派任务、汇总交付卡 | 不直接写业务源码 |
| 需求与架构 | `requirement_architect` | 补全需求七要素、划模块、冻结 API 契约、写 ADR 和人时估算 | 不写实现代码 |
| 核心开发 | `core_developer` | 按冻结契约写分层代码，提交前自检并按审查单改 Bug | 不私自改已定好的接口路径 |
| 安全与规范审查 | `security_code_reviewer` | 跑安全扫描、复杂度体检和契约实现核对 | 只列问题和最小改法，不直接改业务文件 |
| 测试与文档 | `qa_doc_engineer` | 写正常/异常/边界三类单测和可复现 README，核对文档一致性 | 不动业务代码，不编造测试运行结果 |

执行顺序大致如下：

```text
需求输入 -> 主控过规格门禁 -> 架构师冻结契约 -> 核心开发写代码
        -> 安全审查过安全门禁（有 blocker 退回改码）
        -> 测试文档补单测和 README（过契约/测试门禁）-> 主控汇总交付卡
```

## 三道门禁与 MCP 工具

`mcps/dev_engine/` 里写了一套纯 Python 标准库的规则引擎（不依赖第三方包，离线就能跑单测），通过 `mcps/dev_workflow_mcp.py` 暴露 9 个只读 MCP 工具：

1. **门禁一（规格完备）**：`check_spec_completeness` 检查项目名、目标用户、核心功能、技术栈、模块拆分、接口契约和非功能约束，顺便拦掉 `TBD`/`待定`/`暂无` 这类占位词。返回 `blocked` 就不进编码。
2. **门禁二（安全清零）**：`scan_security` 用 Python AST（非 Python 语言走正则回退）扫 10 类常见漏洞（硬编码密钥、SQL/命令注入、`eval`/`exec`、不安全反序列化、路径穿越、裸 `except:`、弱哈希、`verify=False`、`debug=True`）。存在 `blocker` 就打回重写。
3. **门禁三（契约与测试）**：`check_contract_alignment` 核对架构契约、源码路由和文档三方是否一致（会自动归一化 `{id}`/`:id`/`<id>` 路径参数）；`check_test_plan` 检查单测数量、断言数、空壳测试、异常/边界覆盖以及 `time.sleep` 这类不稳定写法。
4. **辅助工具**：`list_stacks`（5 套常用技术栈布局）、`locate_guideline`（按 `DEV-xx-xx` 编号检索知识库）、`check_code_quality`（AST 查函数长度/参数数/圈复杂度/嵌套深度）、`estimate_effort`（MVP 经验人时估算）、`render_delivery_card`（汇总五项检查生成 Markdown 交付卡，只要有阻断项状态一定是 `needs_fix`）。

## 开发时的几个踩坑和取舍

- **为什么 Python 扫描优先用 AST 而不是纯正则**：纯正则特别容易误报，比如参数化 SQL、注释里的示例代码或者测试文件里的假密钥。用 `ast` 解析配合显式豁免规则（注释行、`tests/` 目录、`example`/`placeholder` 占位值、带 `resolve()` + `is_relative_to()` 的路径校验）之后，误报基本消掉了，`evaluation/cases.json` 里专门留了几条误报回归用例防退化。
- **为什么默认端口选 `8776`**：看了一下仓库里其他几个带 MCP 的项目占了 `8765`、`8766`、`8770`、`8772`，就错开选了 `8776`。
- **关于 `mcp` 版本锁定**：`mcps/requirements.txt` 写了 `mcp>=1.2.0,<2`，因为 `mcp 2.x` 把 `FastMCP` 改名了，直接装新版会报错。代码里也加了版本提示。
- **关于 `agent.json` 里的 `model_ids`**：留空了，只填了参考用的 `model_names`，避免绑定我本地/单个租户的模型 ID 导致别人导入后报错。

## 目录结构

```text
dev-workflow-studio/
├── agent.json                           # 1 主控 + 4 子智能体配置
├── README.md
├── CHANGELOG.md
├── mcps/
│   ├── dev_workflow_mcp.py              # FastMCP 服务入口（含 --selftest）
│   ├── requirements.txt
│   ├── README.md
│   └── dev_engine/                      # 纯标准库规则内核
├── knowledge/                           # 8 篇工程规范文档（29 条 DEV-xx-xx）
├── skills/
│   ├── dev-workflow-playbook/SKILL.md
│   └── dev-workflow-playbook.zip        # 可直接上传 Nexent 的技能包
├── examples/                            # 3 份门禁拦截与修复流程记录
├── evaluation/cases.json                # 12 条回归和防误报用例
└── tests/test_dev_engine.py             # 30 个单元测试
```

## 部署与导入步骤

### 1. 启动 MCP 服务

```bash
pip install -r mcps/requirements.txt
cd mcps
python dev_workflow_mcp.py --transport http --port 8776
```

如果 Nexent 跑在 Docker 里，把监听地址改成 `--host 0.0.0.0`，并在平台里把 MCP URL 改为容器能访问到的宿主机地址。

### 2. 上传技能与导入智能体

1. 进入 Nexent「智能体开发 → 选择技能 → 构建技能」，上传 `skills/dev-workflow-playbook.zip`（压缩包内层级为 `dev-workflow-playbook/SKILL.md`）。
2. 在智能体配置页点「导入」，选中 `agent.json`，绑定你当前环境里可用的模型并确认 `dev_workflow` 工具已连上。
3. 在知识库管理里上传 `knowledge/` 下的 8 个 `.md` 文件建立索引，绑定到这 5 个智能体上即可。

## 本地测试

不装 `mcp` 包也能直接测规则引擎：

```bash
# 自检 9 个工具与异常容错（14 项断言）
python mcps/dev_workflow_mcp.py --selftest

# 跑全部单测（含知识库 DEV-xx-xx 编号对齐检查、12 条评估用例和 json/zip 校验）
python -m unittest discover -s tests -v
```

## 目前的局限

- 安全和质量检查都是纯静态分析，不执行用户代码，也不能替代人工代码审计或第三方依赖漏洞扫描；扫描显示 `pass` 只代表没命中当前规则集。
- Python 走 `ast` 解析，TypeScript / Go 等其他语言目前是行级正则检查，精度比不上原生编译器 AST。
- `check_test_plan` 只检查测试代码写得规不规范，不负责实际运行测试；最终还是要自己在本地跑一遍 `pytest` / `unittest`。
- `estimate_effort` 只是按模块和接口数做的经验估算，仅供参考。
