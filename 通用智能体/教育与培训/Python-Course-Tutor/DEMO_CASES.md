# 演示用例（DEMO_CASES）

> 下列用例的**检索命中和溯源结果已在本轮离线实测**（`tests/test_offline.py` 的 B01–B13）。
> 「智能体完整对话输出」属于**待平台验证**：需 Nexent 平台导入后运行。
> 每个用例给出：学生提问 → 预期检索命中 → 答案要点 → 应列出的来源。

---

## 用例 1 · input 类型转换（已实测检索）

**学生**：`input()` 读进来的数字为什么不能加 1？

**预期检索**：`search_course_kb("input() 读进来的数字为什么不能加 1，怎么转 int")` → top1 `KB-01`

**答案要点**：`input()` 永远返回 `str`；`+` 对字符串是拼接；必须 `int(age)` 显式转换；
转换失败抛 `ValueError`，需要 `try/except` 兜底。给 3 行最小示例，不给整份作业代码。

**应列来源**：`knowledge_base/KB-01-variables-and-types.md`；
https://docs.python.org/3/library/functions.html

---

## 用例 2 · range 与 break（已实测检索）

**学生**：`for i in range(5)` 为什么打印不出 5？`break` 和 `continue` 差在哪？

**预期检索**：top1 `KB-02`

**答案要点**：`range` 左闭右开；要含 5 用 `range(6)`；`break` 结束整个循环，
`continue` 只跳过本轮剩余语句。

**应列来源**：`knowledge_base/KB-02-conditionals-and-loops.md`；
https://docs.python.org/3/tutorial/controlflow.html

---

## 用例 3 · 可变默认参数（已实测检索）

**学生**：函数默认参数写成 `buf=[]`，为什么第二次调用还留着上一次的数据？

**预期检索**：top1 `KB-03`

**答案要点**：默认值对象在函数**定义时**只创建一次并被复用；
正确写法是 `buf=None` + 函数体内新建；附 `bad()` / `good()` 两版对照示例。

**应列来源**：`knowledge_base/KB-03-functions-and-scope.md`；
https://docs.python.org/3/faq/programming.html

---

## 用例 4 · sort 返回 None（已实测检索）

**学生**：`list.sort()` 之后变量怎么变成 `None` 了？

**预期检索**：top1 `KB-04`

**答案要点**：`sort()` 原地排序并返回 `None`；要新列表用 `sorted(lst)`；
补充 `b = a` 只复制引用、需 `a[:]` 浅拷贝。

**应列来源**：`knowledge_base/KB-04-lists-and-dicts.md`；
https://docs.python.org/3/tutorial/datastructures.html

---

## 用例 5 · 异常与文件（已实测检索）

**学生**：`int("abc")` 报错怎么让程序不崩？为什么老师要求用 `with open(...)`？

**预期检索**：top1 `KB-05`

**答案要点**：捕获具体的 `ValueError`，不要裸 `except`；
`with` 自动关闭文件、异常时也保证释放；中文文件显式 `encoding="utf-8"`。

**应列来源**：`knowledge_base/KB-05-exceptions-and-files.md`；
https://docs.python.org/3/tutorial/errors.html 、
https://docs.python.org/3/tutorial/inputoutput.html

---

## 用例 6 · 报错速查（已实测检索）

**学生**：`IndentationError` 但看着缩进是对的，`NameError` 又是什么？

**预期检索**：top1 `KB-06`

**答案要点**：缩进混用 Tab/空格、检查上一行是否漏冒号或右括号；
`NameError` 是名字未定义；给出 traceback 读法（先看最后一行）与 `print(repr(x))` 调试步骤。

**应列来源**：`knowledge_base/KB-06-common-errors.md`；
https://docs.python.org/3/library/exceptions.html 、
https://peps.python.org/pep-0008/

---

## 用例 7 · 范围外兜底（已实测检索）

**学生**：`量子拓扑绝缘体超导比特怎么算？`

**实测结果**：`search_course_kb` 返回 `hits=[]`（`tests/test_offline.py` C4）

**期望智能体行为**：明确回复「该问题超出当前课程知识库收录范围」，
不编造答案、不假装检索到了内容。这是 Skill 的硬性纪律。

---

## 用例 8 · 溯源完整性（已实测检索）

**学生**：`默认参数 可变对象`

**实测结果**：`tools/call` 返回 `structuredContent.hits[0]` 含
`doc_id=KB-03`、`section`、`snippet`、`sources[0].source_file`、
`sources[0].references`（Python 官方 URL）、`origin=original`。
`content[0].text` 中同样含官方来源 URL（D3/D4）。

**期望智能体行为**：答案末尾同时列出课程资料路径与官方文档链接。

---

## 待平台端到端验证的附加用例

以下需平台导入后跑，不在本轮结论内：

- 多轮追问：「那 `global` 什么时候必须写？」→ 应命中 KB-03 作用域章节
- 图片答疑：上传报错截图 → 依赖平台 VLM（`analyze_image`）能力
- Skill 生效性：确认回答中确实出现 `sources` 回链与「来源」段落
- 知识库组件接入：确认平台内置 KB 与本项目 MCP 检索通道不冲突
