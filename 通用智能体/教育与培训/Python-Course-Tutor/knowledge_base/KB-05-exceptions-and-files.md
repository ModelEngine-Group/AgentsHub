---
doc_id: KB-05
title: 异常处理与文件读写
topic: 异常与文件
level: 入门
version: 1.0
---

# 异常处理与文件读写

## 1. 异常是什么

程序运行时出错会**抛出（raise）**一个异常对象；若无人捕获，程序终止并打印 traceback。
读 traceback 的正确顺序：从**最后一行**看异常类型与消息，再往上找自己代码里的行号。

常见内置异常：`ValueError`（值不合适）、`TypeError`（类型不匹配）、`NameError`（名字未定义）、
`IndexError`（索引越界）、`KeyError`（字典无此键）、`ZeroDivisionError`、`FileNotFoundError`。

## 2. try / except / else / finally

```python
try:
    n = int(input("请输入整数："))
except ValueError:
    print("输入的不是整数")
else:
    print("结果是", 10 / n)     # 仅当 try 未抛异常时执行
finally:
    print("无论如何都会执行")   # 常用于释放资源
```

- `except` 要**具体到异常类型**，不要裸写 `except:` 或宽泛地 `except Exception: pass`，否则会吞掉真正的 bug。
- 可以写多个 `except` 分支，子类异常要放在父类前面。
- `raise` 可主动抛异常；`raise ValueError("...")` 可自定义消息。

## 3. 文件读写

```python
with open("data.txt", "r", encoding="utf-8") as f:   # 推荐写法
    text = f.read()
```

`with` 会在块结束时**自动关闭文件**，即使中途抛异常也保证关闭。等价于手写 `try/finally: f.close()`。

| 模式 | 含义 |
| --- | --- |
| `"r"` | 只读（默认），文件不存在报 `FileNotFoundError` |
| `"w"` | 只写，**会清空原文件**；不存在则创建 |
| `"a"` | 追加写 |
| `"r+"` | 读写 |

读取方法：`f.read()` 全部、`f.readline()` 一行、`for line in f` 逐行（处理大文件首选）。
写：`f.write(s)`，注意不会自动加换行。

**编码**：Windows 中文环境务必显式写 `encoding="utf-8"`，否则可能 `UnicodeDecodeError`。

## 4. 易错点

- `open()` 后立即 `f.read()` 两次，第二次返回空串（文件指针已到末尾），需要 `f.seek(0)`。
- 路径里的反斜杠在字符串中是转义符：用原始字符串 `r"C:\tmp\a.txt"`、正斜杠或 `pathlib.Path`。
- `except` 里不要静默 `pass`，至少打印或记录，否则调试无从下手。

## 课堂高频问答

- **问：`int("abc")` 报的是什么错，怎么让程序不崩？**
  答：`ValueError`；用 `try/except ValueError` 捕获并提示重新输入。
- **问：为什么老师要求用 `with open(...)`？**
  答：它自动关闭文件、异常时也不泄漏资源，比手动 `close()` 安全。
- **问：`"w"` 模式为什么打开后原文件空了？**
  答：`"w"` 是覆盖写，打开即截断；保留原内容用 `"a"` 追加。
- **问：读中文文件报 `UnicodeDecodeError` 怎么办？**
  答：`open(..., encoding="utf-8")` 显式指定与文件一致的编码。

## 参考来源（稳定公开文档）

- Python 官方教程 §8 Errors and Exceptions — https://docs.python.org/3/tutorial/errors.html
- Python 官方教程 §7.2 Reading and Writing Files — https://docs.python.org/3/tutorial/inputoutput.html
- 内置函数 `open` — https://docs.python.org/3/library/functions.html
- 内置异常层次 — https://docs.python.org/3/library/exceptions.html
- `with` 语句与上下文管理器 — https://docs.python.org/3/reference/compound_stmts.html

> 本文档为课程答疑项目**原创编写**，示例与问答由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
