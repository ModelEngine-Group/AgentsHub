---
doc_id: KB-02
title: 条件判断与循环
topic: 条件循环
level: 入门
version: 1.0
---

# 条件判断与循环

## 1. 条件语句

```python
score = 78
if score >= 90:
    grade = "优秀"
elif score >= 60:
    grade = "及格"
else:
    grade = "不及格"
```

- `if` / `elif` / `else` 后必须有冒号，代码块靠**缩进**（课程统一 4 个空格）划分，不用 `{}`。
- 条件表达式里用 `==` 比较相等；`=` 是赋值，写在条件里会直接 `SyntaxError`。
- 多条件用 `and` / `or` / `not`，不要用 `&&` / `||`。
- `elif` 可以有多条，`else` 最多一条且必须在最后；**只有第一个成立的分支会执行**。

## 2. 真值判定

以下对象在条件中视为 `False`：`False`、`None`、`0`、`0.0`、`""`、`[]`、`{}`、`()`、`set()`。
其余为真。因此可以写 `if not items:` 判断列表为空，而不是 `if len(items) == 0:`。

## 3. for 循环

```python
for i in range(5):        # 0,1,2,3,4 —— range 右端不含
    print(i)

for ch in "abc":          # 直接遍历序列元素
    print(ch)

for idx, val in enumerate(["a", "b"]):   # 同时拿下标和值
    print(idx, val)
```

`range(start, stop, step)` 生成惰性整数序列；`range(1, 10, 2)` 得到 1,3,5,7,9。

## 4. while 循环与 break / continue

```python
n = 0
while n < 3:
    n += 1
    if n == 2:
        continue          # 跳过本次剩余语句，直接进入下一轮
    print(n)              # 输出 1, 3
```

- `break` 立即结束整个循环；`continue` 只结束本轮。
- `while` 应有明确的退出途径，例如条件最终变假或执行 `break`；否则可能形成无限循环。
- Python 的 `for` / `while` 可以带 `else`：循环**正常结束**（没有被 `break`）时执行，容易被忽略。

## 5. 易错点

- 遍历列表时修改它（删元素）会跳项；应遍历副本 `for x in lst[:]` 或新建结果列表。
- `for i in range(len(lst))` 能用但不符合课程风格，优先 `enumerate`。
- 缩进混用 Tab 与空格会触发 `IndentationError` / `TabError`。

## 课堂高频问答

- **问：`range(5)` 为什么打印不出 5？**
  答：`range` 是左闭右开区间，产生 0 到 4 共 5 个数；要含 5 用 `range(6)`。
- **问：`if` 里写了两个条件都成立，会执行两段代码吗？**
  答：不会。`if/elif/else` 是一条链，只执行第一个成立的分支。
- **问：`break` 和 `continue` 有什么区别？**
  答：`break` 结束整个循环，`continue` 只跳过当前这一轮的剩余语句。
- **问：怎么同时拿到列表元素的下标和值？**
  答：用 `enumerate(lst)`，不要手工维护计数器。

## 参考来源（稳定公开文档）

- Python 官方教程 §4 More Control Flow Tools（`if` / `for` / `range` / `break` / `continue` / `pass`）— https://docs.python.org/3/tutorial/controlflow.html
- Python 官方教程 §4.4 break and continue Statements — https://docs.python.org/3/tutorial/controlflow.html
- Python 语言参考 §8.3 The for statement / §8.2 The while statement — https://docs.python.org/3/reference/compound_stmts.html
- 内置类型 `range` — https://docs.python.org/3/library/stdtypes.html

> 本文档为课程答疑项目**原创编写**，示例与问答由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
