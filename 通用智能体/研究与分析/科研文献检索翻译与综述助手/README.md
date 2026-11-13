# 科研文献检索翻译与综述助手

面向需要搜集论文、阅读外文摘要和起草叙述性综述的研究者。可以从关键词或已知题名开始，也可以直接提供需要翻译或对照的论文段落。

| 工作 | 输出 |
| --- | --- |
| 文献检索 | 题名、作者、年份、DOI 或来源链接，以及证据范围 |
| 学术翻译 | 保留术语、数值、单位、限定词与引文编号的译文 |
| 叙述性综述 | 按研究问题整理发现、证据分歧、局限和参考资料 |

`literature-screening`、`literature-translation` 和 `literature-synthesis` 分别提供筛选、翻译和综述流程。Crossref 返回跨学科书目信息。Europe PMC 覆盖生命科学文献，可返回开放文章的摘要。较长的摘要会标记为截断。需要讨论方法细节或从多篇论文归纳结论时，请补充全文或相关段落。

## 在 Nexent 中使用

1. 在能被 Nexent 后端访问的环境运行 `python -m pip install fastmcp==2.14.7`，然后运行 `python mcps/server.py`。服务使用 8080 端口和 `/mcp` 路径，只需向 Nexent 所在的私有网络开放。服务运行环境需要能访问 Crossref 和 Europe PMC。
2. 在 Nexent 注册上述 Streamable HTTP MCP，扫描并确认出现 `search_research_papers`。导入 `agent-export.zip`，选择支持工具调用的模型，将检索工具绑定给智能体后发布。ZIP 包含智能体配置和三个 Skill。MCP 服务在仓库的 `mcps/` 目录单独部署。
3. 试问「请实际检索 Crossref，找文章 Deep Residual Learning for Image Recognition，列出 DOI 并翻译标题。只有书目时请标明证据范围。」可用 DOI `10.1109/CVPR.2016.90` 核对。
4. 在生命科学场景，可试问「请用 Europe PMC 检索 `TITLE_ABS:CRISPR AND OPEN_ACCESS:Y`，从一篇可获取摘要的文章中选取结果句翻译，标明文献链接和证据范围。」
5. 起草综述时，可提供多篇可读摘要或段落，并说明研究问题、时间范围和引用样式。例如「围绕这些论文的评估条件组织中文综述，将可比的结果放在一起，注明每条结论对应的来源。」

数据源可参见 [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) 和 [Europe PMC REST API](https://europepmc.org/RestfulWebService)。
