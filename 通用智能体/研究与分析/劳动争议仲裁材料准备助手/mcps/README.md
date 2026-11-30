# 配置法律知识库和 MCP

在已运行 Nexent v2.8.5 的单用户 Docker 环境中执行。先在 Nexent 模型配置中接入可用的文本向量模型并确认输出维度。本机使用 BGE-small-zh-v1.5，输出 512 维。模型凭据在目标平台配置。

## 初始化两个知识库

在本目录打开终端。Compose 通过同一 Docker 网络访问 Nexent 配置服务。默认网络为 `nexent_network`，接口为 `http://nexent-config:5010`。可在本目录的 `.env` 配置 `NEXENT_NETWORK`、`NEXENT_CONFIG_URL` 和 `NEXENT_IMAGE`。使用国内镜像时，可运行 `docker inspect nexent-config --format '{{.Config.Image}}'` 查询实际镜像。

```sh
docker compose run --rm prepare --models
docker compose run --rm prepare --corpus laws --embedding-model-id N --dimension 512
docker compose run --rm prepare --corpus laws --embedding-model-id N --dimension 512 --apply
docker compose run --rm prepare --corpus cases --embedding-model-id N --dimension 512
docker compose run --rm prepare --corpus cases --embedding-model-id N --dimension 512 --apply
docker compose up -d statutes
```

把 N 和 512 换成实际模型 ID 和输出维度。不带 `--apply` 时只做预检。初始化程序逐条核对标题、正文与来源，写入后回读，使用本目录的 `.law-state` 保存进度和索引指针。同名库内容有冲突时请按帮助指定新名称。法条和案例索引分别保存。启用租户认证的环境需要使用本租户的身份和服务地址。

已经部署六部法条 v1.1 的实例可以原位升级。把 INDEX 换成原法条库的内部索引名，先预检再执行。升级程序会核对旧快照，向原库追加 75 个条号。案例库仍使用上面的独立初始化命令。若共用两份部署目录或迁移了索引指针文件，完成后重启本 MCP 服务以重新读取语料和索引配置。

```sh
docker compose run --rm prepare --corpus laws --index INDEX --upgrade-from-v1 --embedding-model-id N --dimension 512
docker compose run --rm prepare --corpus laws --index INDEX --upgrade-from-v1 --embedding-model-id N --dimension 512 --apply
docker compose restart statutes
```

## 注册并验证工具

在 Nexent 的 MCP 配置添加服务 `cn_statutes`，地址为 `http://cn-statutes-library:8091/mcp`，刷新工具。这个地址由同一 Docker 网络中的后端访问。下列八项应可选。

| 工具 | 用途 |
| --- | --- |
| `statute_version_card` | 按所给日期生成已核验的按款变更及官方来源。单问版本时可直接返回；未完整归档的条文返回空结果，转回常规核查。 |
| `lookup_statute` | 用法名、法名简称和条号定位正文，读取版本说明。 |
| `search_statutes` | 对规范库进行混合检索。 |
| `statute_context` | 检查明文援引及相邻条款。 |
| `verify_statute_quote` | 返回结构化结果，区分整条、节选、与指定条不符、仅匹配归档废止款、条目未收录及输入不足。 |
| `labor_quote_card` | 返回可直接交付的核验结果、对应正文和官网出处。遇到唯一的等长单字替换时给出差异位置。 |
| `list_legal_sources` | 列出本地已收录规范及来源。 |
| `search_labor_cases` | 仅在劳动案例库检索候选，返回案例类型、证据、裁判或仲裁结果、官方链接和比对边界。 |

导入 `../agent.json` 后，在智能体的原生知识库检索工具中勾选法条库和案例库，使用混合检索、返回五条。问“解释（一）第三十二条还剩哪款”和“末位考核解除劳动合同有什么可比案例”可分别检查两个索引。

## 本机逐字核验与复测

在 Docker 主机的浏览器打开[逐字核验](http://127.0.0.1:8091/quote)。表单和 MCP 使用同一份按条快照。聊天可按问题组合工具；只需确定结果时，表单直接提交一次。

### 谁可以访问 8091

- **本机浏览器**通过 `http://127.0.0.1:8091/quote` 打开表单。Compose 的映射 `127.0.0.1:8091:8091` 只在宿主机回环地址发布端口。
- **同一 Docker 网络内的容器**可以直接访问 `http://cn-statutes-library:8091/mcp` 和 `http://cn-statutes-library:8091/quote` 表单。服务在容器内监听 `0.0.0.0:8091`，两个入口都没有应用层身份验证。请只将受信任的容器接入该网络。
- **跨主机使用**时，保留回环映射，在宿主机上配置支持 HTTPS 和身份验证的反向代理，仅向获准的客户端开放所需路径。Nexent 后端使用代理提供的 MCP 地址。若只需远程调用 MCP，可仅开放 `/mcp`，让核验表单继续供本机使用。

随包脚本可将相同输入分别发送至 MCP 和表单，并检查结果、正文及来源。已启动服务后，在本目录执行：

```sh
docker compose exec statutes /opt/backend/.venv/bin/python /app/check_quotes.py --url http://127.0.0.1:8091/mcp --form-url http://127.0.0.1:8091/quote
```

在本目录运行 `python -m unittest -v test_retrieval_plan` 可独立检查“根据”“依据”“适用”后直接接法名和条号的三种写法。该测试使用 Python 标准库，可在启动 MCP 前运行。

## 语料

`articles.json` 包含原六部规范及两部劳动争议司法解释。`collect.py` 用于采集前六部，`collect_judicial.py` 用于核对两部司法解释，更新法条应先在独立目录生成候选快照。解释（一）第三十二条原第一款的废止日期为 2025-09-01，现行检索正文保留原第二款并附注依据。[最高法公布的解释（二）](https://www.court.gov.cn/fabu/xiangqing/472691.html)

`cases.json` 是对八件公开案例逐案撰写的摘要，按标题和本地键区分同一发布页上的案例。各案保留原文定位信息和官网披露的编号，类案比对应回原文核验。[案例来源](CASE_SOURCES.md)

版本比较使用 `repealed_history.json` 保存已核实的旧款及其生效区间，并从法条库精确关联废止依据。该档案随 MCP 分发，单独保存在向量索引外，供逐字核验识别仅匹配旧款的引文。

较长法条原句可用 search_statutes 定位。输入法条中的连续中文片段时，服务先在当前收录正文中核对唯一出处，忽略常见中文断句符号与空白；命中多个条文或输入属于简短争点时仍用检索。逐字核验请使用 verify_statute_quote。
