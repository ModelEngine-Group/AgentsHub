# 验收用例（6 个）

> 复现方式：`python mcps/lint_mcp.py --selftest`
> 前 5 条验证"该报的能报出来"，第 6 条验证"不该报的不要瞎报"。

## 用例 1：可变默认参数（正确性）

输入：

```python
def add_item(item, bucket=[]):
    bucket.append(item)
    return bucket
```

期望：命中 `B006`，说明"默认值在定义时只求值一次，多次调用共享同一列表"。

工具层实际：`total=1, codes=['B006']` ✔

---

## 用例 2：SQL 字符串拼接（安全）

输入：

```python
def get_user(cur, name):
    cur.execute("SELECT * FROM users WHERE name='" + name + "'")
```

期望：命中 `CWE-89` / `B608`，给出参数化查询改写。

工具层实际：`lint_code` → `CWE-89`；`security_scan` → `CWE-89 + B608` ✔

---

## 用例 3：裸 except（正确性）

输入：

```python
def risky():
    try:
        do_something()
    except:
        pass
```

期望：命中 `E722`，说明会吞掉 KeyboardInterrupt、掩盖真实异常。

工具层实际：`total=2, codes=['E722', 'S110']` ✔

---

## 用例 4：文件句柄未用 with（正确性）

输入：

```python
def read_all(path):
    fh = open(path)
    return fh.read()
```

期望：命中 `SIM115`，给出 `with open(...)` 改写。

工具层实际：`total=1, codes=['SIM115']` ✔

---

## 用例 5：循环内发起 HTTP 请求（性能）

输入：

```python
def fetch_all(ids):
    return [requests.get(f"https://api.x/{i}").json() for i in ids]
```

期望：识别为 N+1 类问题，建议批量请求或并发。

说明：该场景静态工具**不覆盖**，属模型推理项 —— 用来验证"工具之外，模型仍能做出领域判断"，这正是本设计的意图（工具管确定性，模型管语义）。

---

## 用例 6：完全正确的代码（防误报，**最关键**）

输入：

```python
def add(a: int, b: int) -> int:
    """返回两数之和。"""
    return a + b
```

期望：**0 个问题**，明确输出"未发现问题"。

工具层实际：`total=0`（lint 与 security 两个模式均为 0）✔

判定意义：如果对一个正确函数也硬凑出几条问题，说明提示词约束失效、工具误报，这个智能体就不可信。**此用例必须通过。**

---

## 汇总

| # | 场景 | 类型 | 工具层 | 依赖模型 |
|---|---|---|---|---|
| 1 | 可变默认参数 | 正确性 | B006 ✔ | 否 |
| 2 | SQL 拼接 | 安全 | CWE-89 + B608 ✔ | 否 |
| 3 | 裸 except | 正确性 | E722 ✔ | 否 |
| 4 | 文件未关闭 | 正确性 | SIM115 ✔ | 否 |
| 5 | 循环内请求 | 性能 | — | 是 |
| 6 | 正确代码 | 防误报 | 0 告警 ✔ | 否 |

前 4 条与第 6 条为**确定性用例**，可在任意环境复现；第 5 条为**语义用例**，用于观察模型推理能力。
