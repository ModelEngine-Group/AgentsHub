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

## 用例 7：日志文案含 SQL 关键字（误报对照）

输入：

```python
def log(msg):
    print("UPDATE failed: " + msg)
```

期望：**不报 CWE-89**。字符串里虽然有 `UPDATE` 关键字，但它没有流向任何数据库调用，只是日志。

工具层实际：`total=0` ✔

判定意义：早期版本的 SQL 规则只要求"出现 SQL 关键字 + 一个加号"，会把这类日志拼接误报成高危注入，进而被提示词的"告警必须逐条出现"放大成"不能合并"。现规则已收紧为「**SQL 字面量 + 动态拼接 + 流向 execute/query 等数据库调用**」三个条件同时满足。

---

## 用例 8：纯常量拼接（误报对照）

输入：

```python
SQL = "SELECT * FROM t WHERE 1=1" + " AND id=1"
```

期望：**不报 CWE-89**。两侧都是字面量，没有外部输入参与，不构成注入。

工具层实际：`total=0` ✔

---

## 用例 9：语法错误的片段（假阴性对照）

输入：

```python
def broken(:
    pass
```

期望：**必须报 `E999`**，且 `security_scan` 模式下同样保留。

工具层实际：`lint_code` → `E999 + invalid-syntax`；`security_scan` → `E999` ✔

判定意义：这是安全工具最有害的一类假阴性。用户"随手粘贴一段片段"是典型场景，AST 解析失败后若 E999 被模式过滤掉、ruff/bandit 对语法错误文件也无输出，`security_scan` 就会返回 `total: 0`，把"完全没检查"伪装成"检查通过"，而提示词的铁律 2（告警必须逐条出现）恰恰不会触发。

---

## 小贴士：哪些用例依赖外部工具

| 标记 | 含义 |
|---|---|
| `B006` `E722` `SIM115` `CWE-89` `CWE-78` `SEC001` `E999` | 内置规则，**零依赖必出** |
| `B608` `B605` `S110` `I001` | 来自 bandit / ruff，未安装时不会出现 |
| `TOOL_RUFF` / `TOOL_BANDIT` | 外部工具执行失败，**不等于"无问题"** |

因此判断"是否通过"时，以内置规则的结果为准；外部工具只做增强。

---

## 汇总

| # | 场景 | 类型 | 工具层 | 依赖模型 |
|---|---|---|---|---|
| 1 | 可变默认参数 | 正确性 | B006 ✔ | 否 |
| 2 | SQL 拼接传入 execute | 安全 | CWE-89 + B608 ✔ | 否 |
| 3 | 裸 except | 正确性 | E722 ✔ | 否 |
| 4 | 文件未关闭 | 正确性 | SIM115 ✔ | 否 |
| 5 | 循环内请求 | 性能 | — | 是 |
| 6 | 正确代码 | 防误报 | 0 告警 ✔ | 否 |
| 7 | 日志含 SQL 关键字 | 防误报 | 0 告警 ✔ | 否 |
| 8 | 纯常量拼接 | 防误报 | 0 告警 ✔ | 否 |
| 9 | 语法错误 | 防假阴性 | E999 ✔ | 否 |

除第 5 条外均为**确定性用例**，可在任意环境用 `--selftest` 复现；第 5 条为**语义用例**，用于观察模型在工具覆盖范围之外的推理表现。
