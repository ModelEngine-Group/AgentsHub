# 全渠道内容分发工作室

把一篇核心内容拆成分平台版本，由四个子智能体分工完成，交付前统一做体例、合规与跨平台一致性检查。

多智能体结构：**1 个主控 + 4 个子智能体**，主控负责定渠道、把门禁、汇总交付；子智能体分别负责策划、图文改写、口播脚本、审核。

---

## 一、为什么是多智能体

单智能体做全渠道分发有两个绕不过去的问题：

1. **角色冲突**。改写要「尽量保留信息」，合规要「尽量删风险表述」，两个目标在同一个提示词里会互相妥协——结果是既没保留住重点，也没通过合规。
2. **无法门禁**。一件事做完才检查，发现问题时已经写了三个平台。多智能体可以把检查插在工序之间：简报不齐不进改写，合规未清不交付。

因此本条目把「写」与「审」拆成不同角色，审核只列问题不改稿，避免自己给自己放行。

## 二、五个智能体的分工

| 智能体 | 名称 | 职责 | 可用工具 | 明确不做 |
| --- | --- | --- | --- | --- |
| 主控 | `omnichannel_content_studio` | 定渠道、验简报、分派、汇总交付 | `list_channels` `locate_playbook` `check_brief` `check_consistency` `render_distribution_card` | 不写正文 |
| 策划 | `content_strategist` | 补全选题简报、定角度与差异点 | `locate_playbook` `check_brief` | 不写正文、不定标题终稿 |
| 改写 | `platform_adapter` | 公众号 / 小红书 / 知乎图文改写 | `locate_playbook` `check_platform_spec` `score_title` `check_compliance` `estimate_reading` | 不改核心主张与数值 |
| 脚本 | `script_writer` | 短视频口播脚本 | `locate_playbook` `check_platform_spec` `estimate_reading` `score_title` `check_compliance` | 一条只讲一个点 |
| 审核 | `compliance_reviewer` | 逐平台合规、体例、跨平台一致性 | `locate_playbook` `check_compliance` `check_platform_spec` `check_consistency` `render_distribution_card` | 只列问题，不改稿 |

在 `agent.json` 中，主控通过 `managed_agents: [1, 2, 3, 4]` 声明四个子智能体，四者的 `managed_agents` 为空数组。整包仍是一个 json，平台一次导入即带出全部五个智能体。

## 三、三道门禁

| 门禁 | 判据 | 不通过时的行为 |
| --- | --- | --- |
| 简报齐全 | `check_brief` ≠ `blocked` | 只问一个最关键问题，不启动改写 |
| 合规清零 | `check_compliance` 无 `block` | 只能交付「草稿 + 风险清单」并标注不可直接发布 |
| 一致性通过 | `check_consistency` ≠ `needs_fix` | 先修实体缺失与错别字，再处理数值差异 |

这三道门禁是「多智能体」相对单智能体的实际价值所在——不是把提示词拆成五份，而是把检查点插进工序之间。

## 四、MCP 工具（9 个，全部只读）

引擎位于 `mcps/content_engine/`，**只用标准库**，可脱离 MCP 单独导入与测试。

| 工具 | 作用 | 方法要点 |
| --- | --- | --- |
| `locate_playbook` | 检索方法论条目 | 编号精确匹配 + 关键词 + 标题相似度三路打分 |
| `check_brief` | 选题简报门禁 | 五项齐全度 + 同质化占位值（TBD、暂无）识别 |
| `check_platform_spec` | 平台体例校验 | 字数、标题、标签、结构要素；下限只警告，上限才阻断 |
| `score_title` | 标题评分 | 六维度加权，每项给出命中证据与改法 |
| `check_compliance` | 合规筛查 | 七类词库 + 豁免规则 + 区间去重，每处命中给出法条与上下文 |
| `check_consistency` | 跨平台一致性 | 实体覆盖、核心信息覆盖率、数值差异、品牌名近似变体 |
| `estimate_reading` | 时长估算 | 口播 260 字/分，图文按平台阅读速率 |
| `render_distribution_card` | 交付卡渲染 | 汇总各平台状态，只汇总不新增判断 |
| `list_channels` | 渠道清单 | 五个渠道的规格摘要 |

设计原则：

- **只做确定性判定**。字数、标签数、词表命中、覆盖率都能复核；「这段写得好不好」不在此范围。
- **宁可漏报，不可误报**。误报会让使用者整体不信任工具，因此「最后」「第一步」中的「最」「第一」不报绝对化，正确文本的子串不报错别字。
- **数值不等于事实**。一致性检查只报「哪个数值出现在哪些平台」，不判断哪个对。

## 五、Skill 与知识库

- **Skill**：`skills/omnichannel-content-playbook/SKILL.md`，规定五步流程、角色交接物、三道门禁、工具调用时机与四条诚信边界。同时提供 `.zip`，按仓库《操作指导》上传。
- **知识库**：`knowledge/` 下 7 章讲义 + 使用说明 + 常见错误速查，统一 `CD-xx-xx` 编号，共 33 个方法论条目、每章附易错点。讲义为原创整理，不含平台官方文档原文摘录。

编号在工具、Skill、知识库三处保持一致：`topics.py` 的 `code` 必须能在对应讲义中以 `## CD-xx-xx` 命中，单测 `test_heading_matches_topic` 会校验这一对应关系，防止知识库漂移。

## 六、目录结构

```
omnichannel-content-studio/
├── agent.json                      # 1 主 + 4 子，含 managed_agents 声明
├── README.md
├── CHANGELOG.md
├── mcps/
│   ├── content_studio_mcp.py       # FastMCP 服务外壳，9 个工具
│   ├── requirements.txt            # mcp>=1.2.0,<2
│   ├── README.md
│   └── content_engine/             # 零依赖规则内核
│       ├── platforms.py            # 平台规格、体例校验、时长估算
│       ├── compliance.py           # 合规词库与分级检测
│       ├── scoring.py              # 标题评分、简报校验
│       ├── consistency.py          # 跨平台一致性
│       ├── topics.py               # 方法论索引
│       └── card.py                 # 交付卡渲染
├── knowledge/                      # 9 篇讲义
├── skills/
│   ├── omnichannel-content-playbook/SKILL.md
│   └── omnichannel-content-playbook.zip
├── examples/                       # 3 份真实输出记录
├── evaluation/cases.json           # 10 条回归用例
└── tests/test_content_engine.py    # 79 个单测
```

## 七、部署

### 1. 安装依赖

```bash
pip install -r mcps/requirements.txt
```

必须锁定 `mcp>=1.2.0,<2`：mcp 2.x 将 `FastMCP` 更名为 `MCPServer` 且参数有变，导入会直接失败。装成 2.x 时服务会给出明确提示而非堆栈。

### 2. 启动 MCP 服务

```bash
cd mcps
python content_studio_mcp.py                       # stdio
python content_studio_mcp.py --transport http --port 8772
```

默认端口 **8772**（其他条目的数学工具占用 8765、8770）。换端口不需要改代码，`allowed_hosts` 会按实际端口生成。

### 3. 上传技能

在平台「技能」页上传 `skills/omnichannel-content-playbook.zip`，技能名须为 `omnichannel-content-playbook`。zip 内层级必须是 `omnichannel-content-playbook/SKILL.md`，不要多套一层。

### 4. 导入智能体

在智能体配置页点击「导入」，选择 `agent.json`。导入后应看到 5 个智能体，主控为 `omnichannel_content_studio`。

若部署在 Nexent 同宿主机，`agent.json` 中的 `mcp_url` 为 `http://127.0.0.1:8772/mcp`；跨容器部署时改为容器网络内地址。

### 5. 绑定知识库

将 `knowledge/` 下 9 个 md 文件作为语料建立知识库并绑定到五个智能体。索引完成后可用「用小户型净水器的例子演示一次全流程」验证能否引用 `CD-` 编号。

## 八、验证

```bash
cd tests && python -m unittest test_content_engine -v     # 79 个单测
cd mcps   && python content_studio_mcp.py --selftest      # 11 项断言，不依赖 mcp 包
```

`--selftest` 覆盖 9 个工具的典型路径与 3 个错误路径（未知平台、非法 mode、空参数），可在没有 mcp 依赖的机器上运行。

`evaluation/cases.json` 是 10 条回归用例，改动规则引擎后应重跑；其中 EC-07（合规豁免）与 EC-09（错别字子串）是误报防护用例，在开发中实际出现过问题。

## 九、已知限制

1. **平台规格是经验值**。所有字数、标题长度、标签数量的数值来自长期实践观察，平台会调整，发布前应以平台后台为准。工具返回值中带 `spec_source` 字段说明这一点。
2. **合规检查为筛查，不是法律意见**。法条编号指向现行《广告法》，但同一句话在不同品类与发布主体下结论可能不同，须法务确认。
3. **错别字检测只看中部单字替换**。首尾单字写错（如「轻氧净水汽」）检不出，这是为避免滑动窗口误报而作的取舍。
4. **覆盖率是字面匹配**。同义改写（「一年一换」与「12 个月」）会被判为未覆盖，需人工确认。
5. **不支持多语言**。中文分词与计数按中文字符处理，纯英文内容的字数统计口径会偏保守。
6. **`model_ids` 留空**。模型与租户绑定，硬编码会让他人导入后引用失效，因此只填 `model_names`。
7. **不支持配图生成**。图文平台的实际发布还需封面与内文配图，本条目只处理文字。

## 十、样例

`examples/` 下三份为实际运行记录，数字取自真实返回值：

- `01-选题简报门禁.md`：简报不足 → 阻塞 → 补全 → 放行
- `02-公众号转小红书改写.md`：标题从 46 分改到 82.5 分，体例与合规检查
- `03-跨平台一致性核验.md`：抓出品牌名错别字（轻养→轻氧）与覆盖率不足
