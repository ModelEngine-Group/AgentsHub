# 多语言界面发布巡检助手

对照源语言与待发布语言的嵌套 JSON，定位缺失文案、空译文、命名参数差异、ICU 语法错误、富文本标签与选择分支变化。使用 FormatJS 官方 ICU 解析器，保留 JSON Pointer 和语法错误位置。复数的语言类别允许不同，例如中文可以使用 other 分支。

## 运行示例

MCP 主机需要 Python 3.11+、Node.js 20+。在 `mcps` 目录执行 `npm ci --ignore-scripts` 安装固定版本的 ICU 解析器，然后在智能体根目录执行以下命令。

```sh
python mcps/server.py examples/source.json examples/target.json
python mcps/server.py examples/source.json examples/fixed.json
```

第一条应检出 welcome 缺少 name、cart 缺少 other 和 save 为空，共三项错误。第二条应为零项。目录叶子需要是 ICU 消息字符串，JSON 中的重复键会返回输入错误。富文本标签和 ICU 消息中的文本均作为材料处理。

## 接入 Nexent

在 MCP 主机安装 `fastmcp==2.14.7`，运行 `python mcps/server.py --host 0.0.0.0 --port 8080`。在 Nexent 中以 `localization-release-review` 为名注册该主机的 `/mcp` 服务并扫描工具。导入 `agent-export.zip`，选择可用模型，确认 `review_localization` 和两个 Skill，发布智能体。

每条消息最多 8000 字符，目录最多 1500 条。检查结果覆盖资源语法与声明的变量、分支和标签。翻译含义、动态布局、字体与实际语言渲染效果需要界面复测。语义差异标为 review，修复建议经人工核对后应用。

参考 [FormatJS ICU 解析器](https://formatjs.github.io/docs/icu-messageformat-parser/) 和 [ICU 消息语法](https://formatjs.github.io/docs/core-concepts/icu-syntax/)。
