---
doc_id: KB-04
title: 列表、元组与字典
topic: 列表字典
level: 入门
version: 1.0
---

# 列表、元组与字典

## 1. 列表 list（可变、有序）

```python
nums = [3, 1, 2]
nums.append(4)          # [3, 1, 2, 4]
nums.insert(0, 9)       # [9, 3, 1, 2, 4]
nums.sort()             # 原地排序：[1, 2, 3, 4, 9]
nums[0] = 0             # 支持按索引改
first, *rest = nums     # 解包
nums[1:3]               # 切片，左闭右开
```

- 索引从 **0** 开始，负数表示倒数：`nums[-1]` 是最后一个。
- 切片 `lst[a:b]` 不含 `b`，且返回**新列表**，不会改动原列表。
- `list.sort()` 原地排序返回 `None`；`sorted(lst)` 返回新列表。写 `lst = lst.sort()` 会得到 `None`，是高频错误。

## 2. 列表的复制与引用

```python
a = [1, 2, 3]
b = a            # b 和 a 指向同一个列表对象
b.append(4)      # a 也变成 [1,2,3,4]

c = a[:]         # 浅拷贝（或 a.copy() / list(a)）
```

嵌套列表要深拷贝用 `copy.deepcopy`。函数参数传列表时传的是**引用**，函数内 `append` 会影响外部。

## 3. 元组 tuple（不可变、有序）

```python
point = (1, 2)
single = (42,)   # 只有一个元素必须加逗号，否则是整数
x, y = point     # 元组解包
```

元组创建后不能增删或替换元素，但元组内部引用的可变对象仍可被修改。常用于函数多返回值；只有所有元素都可哈希的元组才能作为字典键。

## 4. 字典 dict（键值对）

```python
stu = {"name": "小明", "score": 90}
stu["score"]            # 90；键不存在会 KeyError
stu.get("age", 0)       # 0；推荐用 get 提供默认值
stu["age"] = 18         # 新增/修改
for k, v in stu.items():
    print(k, v)
```

- 键必须是**可哈希**对象（字符串、数字，以及所有元素均可哈希的元组可以；列表、字典不行）。例如 `(1, 2)` 可作键，`(1, [])` 不可作键。
- Python 3.7+ 字典保持插入顺序。
- `in` 判断的是**键**是否存在，不是值。
- 遍历时不要增删字典，会 `RuntimeError: dictionary changed size during iteration`。

## 5. 列表推导式

```python
squares = [x * x for x in range(5) if x % 2 == 0]   # [0, 4, 16]
```

等价于 `for` + `append`，但更简洁。课程要求能读懂，不要求写复杂嵌套推导式。

## 课堂高频问答

- **问：`list.sort()` 之后为什么变量变成 `None`？**
  答：`sort()` 是原地操作并返回 `None`，要新列表请用 `sorted(lst)`。
- **问：把列表赋值给另一个变量，改一个为什么两个都变？**
  答：赋值只复制了引用，两个名字指向同一对象；用 `a[:]` 或 `a.copy()` 做浅拷贝。
- **问：字典取不存在的键怎么不报错？**
  答：用 `d.get(key, default)`，或先 `if key in d:`。
- **问：列表和元组最大的区别是什么？**
  答：列表可变，元组的元素引用不可替换。所有元素均可哈希的元组可当字典键；包含列表的元组和列表本身都不能当键。

## 参考来源（稳定公开文档）

- Python 官方教程 §3.1.3 Lists / §5 Data Structures — https://docs.python.org/3/tutorial/introduction.html 、 https://docs.python.org/3/tutorial/datastructures.html
- Python 官方教程 §5.4 Dictionaries / §5.1.3 List Comprehensions — https://docs.python.org/3/tutorial/datastructures.html
- Python 语言参考 §3.2 序列与映射类型 — https://docs.python.org/3/reference/datamodel.html
- 标准库 `copy` 模块 — https://docs.python.org/3/library/copy.html

> 本文档为课程答疑项目**原创编写**，示例与问答由作者自行设计；上述链接仅作为概念依据的稳定出处，未复制其正文。
