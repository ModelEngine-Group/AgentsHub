---
doc_id: KB-01
title: 变量、数据类型与类型转换
topic: 变量类型
level: 入门
version: 1.0
---

# 变量、数据类型与类型转换

## 1. 变量是"名字"，不是"盒子"

`x = 10` 的准确含义是：创建一个整数对象 `10`，再把名字 `x` 绑定到它。
Python 变量本身没有类型，**类型属于对象**。所以同一个名字可以先绑定整数，再绑定字符串：

```python
x = 10        # x 指向 int 对象
x = "十"      # 现在 x 指向 str 对象，合法
```

用 `type(x)` 查看对象类型，用 `isinstance(x, int)` 做类型判断（推荐，能正确处理继承）。

## 2. 课程要求掌握的四种内置类型

| 类型 | 例子 | 说明 |
| --- | --- | --- |
| `int` | `42`, `-7` | 整数，Python 3 无大小上限 |
| `float` | `3.14`, `1e-3` | 浮点数，二进制近似表示 |
| `str` | `"hello"` | 不可变字符序列，支持索引与切片 |
| `bool` | `True`, `False` | `bool` 是 `int` 的子类，`True == 1` |

另外有两个高频"空值"概念：`None`（表示"没有值"，类型是 `NoneType`）与空容器 `""` / `[]` / `{}`。
判断是否为 `None` 一律用 `is None`，不要用 `== None`。

## 3. 类型转换

```python
int("123")      # 123
float("3.5")    # 3.5
str(42)         # "42"
int(3.9)        # 3   向零截断，不是四舍五入
int("3.9")      # ValueError：字符串形式的小数不能直接转 int
bool("")        # False；bool("0") 为 True（非空字符串都是 True）
```

**规则**：转换不会自动返回默认值。字符串内容不符合数值格式通常抛 `ValueError`；传入不支持的类型（如 `int(None)`）会抛 `TypeError`。需要兜底时，应根据输入类型捕获对应异常。

## 4. 易错点

- `input()` 返回的永远是 `str`。`age = input()` 之后直接 `age + 1` 会报 `TypeError`，必须先 `int(age)`。
- `0.1 + 0.2 == 0.3` 为 `False`。比较浮点数应使用容差：`abs(a - b) < 1e-9`，或用 `decimal.Decimal`。
- `is` 比较身份，`==` 比较值。小整数有缓存，`a is b` 可能"碰巧"成立，不要用它比较数值。

## 课堂高频问答

- **问：`x = 5` 之后 `x = "5"`，是把整数改成字符串了吗？**
  答：不是。原来的整数对象没变，只是名字 `x` 重新绑定到了新的字符串对象。
- **问：`input()` 读进来的数字为什么不能算加法？**
  答：因为它是字符串，`+` 对字符串是拼接。需要 `int()` 显式转换。
- **问：怎么判断一个变量"什么都没有"？**
  答：用 `x is None`。空字符串、0、`[]` 都不是 `None`。

## 参考来源（稳定公开文档）

- Python 官方教程 §3.1 Using Python as a Calculator — https://docs.python.org/3/tutorial/introduction.html
- Python 语言参考 §3.2 The standard type hierarchy — https://docs.python.org/3/reference/datamodel.html
- Python 官方教程 §3.1.1 Numbers / §3.1.2 Text — https://docs.python.org/3/tutorial/introduction.html
- 内置函数 `type` / `isinstance` / `int` / `input` — https://docs.python.org/3/library/functions.html

> 本文档为课程答疑项目**原创编写**，示例与问答由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
