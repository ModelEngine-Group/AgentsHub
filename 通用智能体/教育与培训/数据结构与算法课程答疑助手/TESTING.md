# 测试记录

本文件记录交付前可离线完成的自测，以及导入 Nexent 后应完成的平台测试项。

## 1. 离线自测（已执行）

| 项目 | 方法 | 结果 |
| --- | --- | --- |
| agent.json 结构 | `python -m json.tool agent.json` 解析 | 通过，字段齐全 |
| 工具绑定 | 解析 agent.json 的 tools/skill_names | 通过：知识库检索 + 3 项 MCP + dsa-tutoring 技能 |
| 知识库覆盖 | 统计 knowledge/ 下条目编号 | 通过：9 个文件（8 章 + 目录），44 个知识点 |
| 编号唯一性 | 检索 DS-Cxx-yy 编号 | 通过，无重复 |
| MCP 语法 | `python -m py_compile mcps/server.py mcps/verify-mcp.py` | 通过 |
| 工具逻辑 | 直接调用 server.py 中函数核对预期值 | 通过（见下） |

MCP 工具逻辑核对：

- `binary_search([1,3,5,7,9,11], 9)` → found=True, index=4, steps=2。
- `binary_search([1,3,5], 4)` → found=False, index=-1。
- `sort_check([5,2,4,1], "insertion")` → sorted=[1,2,4,5], stable=True。
- `sort_check([5,2,4,1], "quick")` → sorted=[1,2,4,5], stable=False。
- `complexity_table(1000)` → O(n)=1000, O(n log2 n)≈9966, O(n^2)=1000000。
- 非升序输入调用 binary_search 返回错误提示。

## 2. 平台测试（导入 Nexent 后执行）

| 编号 | 测试项 | 预期 |
| --- | --- | --- |
| P-01 | 上传 knowledge/ 全部 Markdown 后检索「循环队列队满」 | 命中 DS-C03-03 |
| P-02 | 上传 SKILL.md 后智能体可加载 dsa-tutoring | 技能启用成功 |
| P-03 | MCP 连通性检查 | 列出 binary_search、sort_check、complexity_table |
| P-04 | 导入 agent.json 并选择模型与知识库 | 导入成功，可发布 |
| P-05 | 问「在 [1,3,5,7,9,11] 里二分查找 9」 | 调用工具，给出下标 4、2 次比较 |
| P-06 | 问「只给提示：怎么删除 BST 两个孩子的结点」 | 只给一个提示，不泄露完整步骤 |
| P-07 | 问「快排和归并区别」 | 命中 DS-C08-04、DS-C08-06，从稳定性/空间/最坏复杂度比较 |
| P-08 | 问课程范围外问题 | 说明超纲并引导请教教师 |
| P-09 | 同一问题重复执行 3 次 | 结论方向一致，引用编号一致 |
| P-10 | 回答末尾含免责声明 | 含「以教师讲解与教材为准」 |

## 3. 一致性说明

提示词与 Skill 均要求：只引用本次检索命中条目；提示模式不泄露答案；工具仅作核对；须注明免责声明。上述约束用于保证多次执行结论方向一致。平台侧 P-05 至 P-10 需导入后由维护者实测确认。
