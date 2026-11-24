# 知识库来源说明（SOURCES）

## 1. 原创性声明

`knowledge_base/KB-01` ~ `KB-06` 共 6 篇文档由本项目**独立编写**，用于「Python 程序设计」课程答疑：

- 讲解文字、章节组织、课堂问答、错误样例、调试流程均为作者自行撰写；
- 代码示例为配合知识点自行设计的最小示例，未复制任何教材、课件或题库内容；
- 每篇末尾列出**稳定公开文档链接**作为概念依据（Python 官方文档 / PEP），仅用于说明"该结论可在哪份权威文档核对"，**未复制其正文**；
- 全部链接指向版本无关的 `docs.python.org/3/...` 与 `peps.python.org` 固定路径，属于长期稳定的官方地址，不含任何账号、密钥或私有资源。

## 2. 稳定文档来源清单

| 编号 | 来源 | 覆盖知识点 | 稳定地址 |
| --- | --- | --- | --- |
| S1 | Python 官方教程 · 绪论 / 数字与文本 | 变量、int/float/str、类型转换 | https://docs.python.org/3/tutorial/introduction.html |
| S2 | Python 官方教程 · 流程控制 | if / for / while / range / break / continue / 函数定义 | https://docs.python.org/3/tutorial/controlflow.html |
| S3 | Python 官方教程 · 数据结构 | 列表、切片、列表推导式、字典、元组 | https://docs.python.org/3/tutorial/datastructures.html |
| S4 | Python 官方教程 · 错误与异常 | 异常类型、try/except/else/finally | https://docs.python.org/3/tutorial/errors.html |
| S5 | Python 官方教程 · 输入输出 | open、with、读写模式、编码 | https://docs.python.org/3/tutorial/inputoutput.html |
| S6 | 内置函数参考 | type / isinstance / int / input / open / sorted | https://docs.python.org/3/library/functions.html |
| S7 | 内置异常索引 | ValueError / TypeError / NameError / IndexError 等 | https://docs.python.org/3/library/exceptions.html |
| S8 | 语言参考 · 数据模型 | 类型层次、可变/不可变、可哈希 | https://docs.python.org/3/reference/datamodel.html |
| S9 | 语言参考 · 执行模型 | 作用域 LEGB、global / nonlocal | https://docs.python.org/3/reference/executionmodel.html |
| S10 | 官方 FAQ · 编程 | 默认参数共享等常见疑问 | https://docs.python.org/3/faq/programming.html |
| S11 | PEP 8 | 4 空格缩进等代码风格 | https://peps.python.org/pep-0008/ |

## 3. 引用与溯源规则

MCP 工具 `search_course_kb` 返回的每条命中都带 `sources` 字段，包含：

- `doc_id` / `title` / `section`：命中了本项目哪篇文档的哪一节；
- `source_file`：知识库内相对路径；
- `references`：该文档对应的稳定官方来源 URL 列表；
- `origin`：`original`（本项目原创）或 `official_reference`（仅作概念核对）。

**答疑助手回答时必须**：结论取自 `source_file` 的知识文档 → 在答案末尾列出 `references` → 不得声称引用了未检索到的内容。若检索无命中，应明确说"课程知识库中未收录该问题"，而不是自行编造。

## 4. 许可与复用

本项目知识文档随智能体一同以仓库 MIT License 提供；Python 官方文档的版权归 PSF 所有，此处仅作链接引用，不构成对官方文档内容的再分发。
