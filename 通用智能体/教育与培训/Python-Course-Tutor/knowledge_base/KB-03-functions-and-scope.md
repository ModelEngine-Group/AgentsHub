---
doc_id: KB-03
title: 函数、参数与作用域
topic: 函数
level: 入门
version: 1.0
---

# 函数、参数与作用域

## 1. 定义与调用

```python
def add(a, b=0):
    """返回两个数的和（文档字符串）。"""
    return a + b

add(3)        # 3，b 使用默认值
add(3, 4)     # 7
add(b=4, a=3) # 7，关键字参数可打乱顺序
```

- `def` 后要有冒号，函数体缩进。
- `return` 结束函数并带回结果；**没有 `return` 的函数返回 `None`**。
- 函数必须先定义再调用（调用语句执行时名字必须已绑定）。

## 2. 参数形式

| 形式 | 写法 | 要点 |
| --- | --- | --- |
| 位置参数 | `def f(a, b)` | 按位置依次绑定 |
| 默认参数 | `def f(a, b=1)` | 默认参数必须放在非默认参数之后 |
| 关键字参数 | `f(b=2, a=1)` | 调用时按名字绑定 |
| 可变位置参数 | `def f(*args)` | 收成元组 |
| 可变关键字参数 | `def f(**kwargs)` | 收成字典 |

**课程最重要的坑**：默认参数不要用可变对象。

```python
def bad(x, buf=[]):        # 错误：默认值在函数定义时只创建一次
    buf.append(x)
    return buf

bad(1)   # [1]
bad(2)   # [1, 2]  ← 不是 [2]

def good(x, buf=None):     # 正确写法
    if buf is None:
        buf = []
    buf.append(x)
    return buf
```

## 3. 作用域（LEGB）

名字查找顺序：**L**ocal（本函数）→ **E**nclosing（外层嵌套函数）→ **G**lobal（模块）→ **B**uilt-in（内置）。

```python
count = 0                  # 全局
def inc():
    global count           # 声明要修改全局变量
    count += 1
```

- 函数内**只读取**全局变量不需要 `global`；一旦在函数内给它赋值，Python 就认为它是局部变量，赋值前读取会报 `UnboundLocalError`。
- 嵌套函数修改外层变量用 `nonlocal`。
- 课程建议：尽量通过参数传入、通过 `return` 返回，少用 `global`。

## 4. 返回值

`return a, b` 实际返回一个**元组**，可用 `x, y = f()` 解包。函数可以有多条 `return`，但只执行到第一条。

## 课堂高频问答

- **问：函数里没写 `return`，调用后拿到什么？**
  答：拿到 `None`。例如 `print()` 的返回值就是 `None`。
- **问：默认参数写成 `buf=[]` 为什么第二次调用还留着上一次的数据？**
  答：默认值对象在函数**定义时**创建一次并被复用，应改用 `None` 在函数体内新建。
- **问：`global` 什么时候必须写？**
  答：当需要在函数内给全局变量**重新赋值**时。只读取不用写。
- **问：`return a, b` 返回了几个值？**
  答：一个元组对象，只是语法上可以解包成两个变量。

## 参考来源（稳定公开文档）

- Python 官方教程 §4.6 Defining Functions — https://docs.python.org/3/tutorial/controlflow.html
- Python 官方教程 §4.7 More on Defining Functions（默认参数、关键字参数、`*args`/`**kwargs`）— https://docs.python.org/3/tutorial/controlflow.html
- Python 官方 FAQ「Why are default values shared between objects?」— https://docs.python.org/3/faq/programming.html
- Python 语言参考 §4.2 Naming and binding / `global` 与 `nonlocal` — https://docs.python.org/3/reference/executionmodel.html

> 本文档为课程答疑项目**原创编写**，示例与问答由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
