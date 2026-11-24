# 课程答疑助手（CourseQA-Assistant）

> 作者：牛子铭　学号：20252402　学校：重庆大学
> 基于 [Nexent](https://modelengine-group.github.io/nexent/zh/getting-started/overview.html) 平台构建

## 一、简介

面向《数字逻辑》与《数据结构》两门课程的答疑智能体。能讲概念、能手算、能批改作业、能查代码，
**所有数值结论都由工具验算，不凭模型记忆**。

## 二、能力

| 能力 | 说明 |
| --- | --- |
| 概念答疑 | 判断考点 → 检索知识库 → 给出定义、区别、适用场景 |
| 计算题 | 进制/补码/卡诺图/排序过程/建树/最短路，一律调用 MCP 工具验算 |
| 习题批改 | 用 `exercise-grader` 技能：按步骤给分、错误四分类、给自检方法 |
| 代码检查 | 用 `code-reviewer` 技能：P0–P3 分级、最小反例、最小补丁 |
| 记忆 | 通过 memory MCP 记录学生薄弱知识点 |

## 三、依赖

| 依赖 | 说明 |
| --- | --- |
| 模型 | `DeepSeek-V4-Pro`（或任意 OpenAI 兼容模型） |
| 知识库 | 「课程答疑知识库」，本文档 `knowledge/` 提供 10 份源文档 |
| 向量模型 | `BGE-Small-ZH`（512 维）或 `BAAI/bge-m3` |
| Skill | `exercise-grader`、`code-reviewer`（见 `skills/`，也可直接导入压缩包） |
| MCP | 自建 `course-tools`（6 工具）+ `sequential-thinking` + `filesystem` + `memory` |

### 自建 MCP：course-tools

| 工具 | 作用 |
| --- | --- |
| `num_convert` | 任意进制互转（含小数） |
| `twos_complement_calc` | 补码加减 + 溢出判断（返回 Cs/C1 与溢出标志） |
| `kmap_simplify` | 卡诺图 / Quine-McCluskey 化简（支持无关项） |
| `sort_trace` | 冒泡/插入/选择/快排/归并的逐趟过程 |
| `tree_from_traversal` | 先序+中序还原树，输出后序、层次、高度 |
| `dijkstra_trace` | Dijkstra 逐轮计算表 |

> MCP 采用容器 + stdio 代理方式接入，源码内联在启动命令中，安装见 `mcp/course-tools/`（如未随包提供，可按 README 第七节重建）。

## 四、导入步骤

1. **建知识库**：上传 `knowledge/` 下 10 份 Markdown，向量模型选 BGE 类模型，等状态「已就绪」
2. **导入技能**：`skills/exercise-grader.zip`、`skills/code-reviewer.zip` 上传到「技能」
3. **导入智能体**：`agent.json` → 智能体开发 → 导入
4. **重新绑定知识库**：工具里 `knowledge_base_search` 重新选择你的知识库索引
5. **绑定 MCP 工具**：工具 → MCP 服务 → 勾选 `num_convert` 等 6 个 + `sequentialthinking` + `read_file`
6. **发布**：选择可见用户组

## 五、提示词要点

- 先判考点 → 再检索 → 再工具验算 → 最后分步讲解
- 数值类必须调用工具，不得凭记忆断言
- 知识库没有的内容明确说「资料里没有」，不编造教材页码
- 输出结构：结论 → 关键步骤 → 易错点 → 自检方法

## 六、测试记录（Nexent v2.8.3 + DeepSeek-V4-Pro）

| 提问 | 工具调用 | 结果 |
| --- | --- | --- |
| 循环队列怎么判断队满/空 | search_memory → knowledge_base_search | 正确给出判空/判满/元素个数公式，带引用 |
| 用 8 位补码算 100+56，会溢出吗 | …→ twos_complement_calc | 返回 `1001 1100`、Cs=0、C1=1、判定溢出，并解释同号得异号 |
| 栈和队列的区别 | knowledge_base_search | 表格对比 + 应用场景 |

## 七、重建 MCP（可选）

若目标环境没有 `course-tools`，可用 Python 重建：

```bash
pip install "mcp<2"
# server.py 实现 6 个工具，使用 FastMCP，stdio 传输
python server.py   # 由 Nexent 容器 MCP 代理托管
```

## 八、已知限制

- 知识库覆盖数字逻辑 4 章 + 数据结构 5 章，不含模拟电子、编译原理等
- 价格、学期安排等时效信息不在知识库内
- 代码检查为静态分析，不保证编译通过
