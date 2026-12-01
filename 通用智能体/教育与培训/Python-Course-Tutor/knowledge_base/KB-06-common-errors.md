---
doc_id: KB-06
title: 常见错误速查与调试方法
topic: 常见错误
level: 入门
version: 1.0
---

# 常见错误速查与调试方法

> 本表按「报错信息 → 典型原因 → 处理方式」组织，供答疑时快速定位。

## 1. 语法与缩进类

| 报错 | 典型原因 | 处理 |
| --- | --- | --- |
| `SyntaxError: invalid syntax` | 漏冒号、括号不配对、用了中文标点、把 `=` 写进条件 | 检查报错行的**上一行**是否缺 `)` 或 `:` |
| `IndentationError` / `TabError` | 缩进不一致、混用 Tab 与空格 | 统一改成 4 个空格，编辑器开启"显示空白字符" |
| `SyntaxError: expected ':'` | `if` / `for` / `def` / `while` 后漏冒号 | 补冒号 |

## 2. 名字与类型类

| 报错 | 典型原因 | 处理 |
| --- | --- | --- |
| `NameError: name 'x' is not defined` | 变量未赋值就使用、拼写错误、函数定义在调用之后 | 确认赋值语句已执行、检查拼写 |
| `TypeError: can only concatenate str (not "int") to str` | `input()` 结果未转 `int` 就参与运算/拼接 | 显式 `int()` 或用 f-string |
| `TypeError: 'NoneType' object is not subscriptable` | 把 `list.sort()` / `append()` 的返回值当列表用 | 这些方法原地修改并返回 `None` |
| `UnboundLocalError` | 函数内给全局变量赋值同时又读取它 | 用 `global` 声明，或改为参数传入 |

## 3. 索引与键值类

| 报错 | 典型原因 | 处理 |
| --- | --- | --- |
| `IndexError: list index out of range` | 索引从 0 开始，`lst[len(lst)]` 越界；循环里删了元素 | 用 `for x in lst` 或 `enumerate` |
| `KeyError: 'age'` | 字典键不存在 | 用 `d.get("age", 默认)` 或先 `in` 判断 |
| `ValueError: invalid literal for int()` | 把非数字字符串转整数 | 先校验或 `try/except ValueError` |

## 4. 逻辑类（不报错但结果错）

- `0.1 + 0.2 != 0.3`：浮点精度，用容差比较。
- 默认参数 `buf=[]` 被多次调用共享：改用 `None` 哨兵（见 KB-03）。
- `b = a` 之后改 `b` 影响 `a`：赋值只复制引用，用 `a[:]` / `copy()`。
- 遍历列表时删除元素导致跳项：遍历副本 `lst[:]`。
- `range(5)` 以为能取到 5：右端开区间。

## 5. 调试方法（课程推荐流程）

1. **读最后一行**：异常类型 + 消息。
2. **定位行号**：traceback 里找自己写的那个文件与行。
3. **打印中间值**：`print(repr(x))` 或 f-string `print(f"x={x!r}, type={type(x)}")`；`repr` 能看清字符串里的空格与换行。
4. **缩小范围**：注释掉一半代码，二分定位。
5. **最小复现**：把问题抽成 5 行以内的小脚本再问人或查文档。

## 课堂高频问答

- **问：`NameError` 和 `TypeError` 怎么区分？**
  答：前者是"名字不存在"，后者是"对象类型不支持这个操作"。
- **问：程序不报错但答案不对，怎么查？**
  答：属于逻辑错误，用 `print(repr(...))` 打印中间值和类型，或二分注释缩小范围。
- **问：`IndexError` 为什么总是差一个？**
  答：索引从 0 开始，长度 n 的列表最大下标是 n-1；`range(len(lst))` 是对的，`range(len(lst)+1)` 会越界。
- **问：报错行看起来没问题怎么办？**
  答：检查上一行是否漏了右括号、冒号，或用了中文全角标点。

## 参考来源（稳定公开文档）

- Python 官方教程 §8.2 Handling Exceptions / §8.3 Raising Exceptions — https://docs.python.org/3/tutorial/errors.html
- 内置异常类型索引 — https://docs.python.org/3/library/exceptions.html
- Python 官方 FAQ Programming / Design — https://docs.python.org/3/faq/programming.html
- PEP 8 代码风格（缩进 4 空格）— https://peps.python.org/pep-0008/

> 本文档为课程答疑项目**原创编写**，错误样例与调试流程由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
