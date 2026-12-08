"""工程方法论索引（DEV-xx-xx 编号与 knowledge/ 讲义标题一一对应）。"""

from __future__ import annotations

import difflib
import re

TOPICS: list[dict] = [
    # 第 1 章：需求拆解与规格门禁
    {
        "code": "DEV-01-01",
        "chapter": "01-需求拆解与规格门禁",
        "title": "需求规格七要素与完备性门禁",
        "keywords": ["需求", "规格", "门禁", "七要素", "MVP", "阻塞", "拆解"],
        "summary": "编码前必须齐备项目名称、目标用户、核心功能、技术栈、模块划分、接口契约与非功能约束七项，缺核心项不得直接写代码。",
    },
    {
        "code": "DEV-01-02",
        "chapter": "01-需求拆解与规格门禁",
        "title": "模糊需求的单点追问原则",
        "keywords": ["模糊需求", "追问", "澄清", "边界", "范围", "反问"],
        "summary": "规格缺失时每次只追问 1–2 个决定架构走向的最关键问题（如核心场景、技术栈偏好），不一次性抛出十连问。",
    },
    {
        "code": "DEV-01-03",
        "chapter": "01-需求拆解与规格门禁",
        "title": "MVP 范围冻结与非目标声明",
        "keywords": ["MVP", "范围", "非目标", "演进", "迭代", "降级"],
        "summary": "明确一期必做与本期不做（Non-Goals），将复杂需求拆分为可独立验收的垂直切片。",
    },
    {
        "code": "DEV-01-04",
        "chapter": "01-需求拆解与规格门禁",
        "title": "占位值识别与防幻觉规则",
        "keywords": ["占位值", "TBD", "待定", "空值", "幻觉", "补全"],
        "summary": "严禁将 TBD、待定、后续补充等占位字符串视作已确认规格，避免下游开发智能体自行编造业务假设。",
    },
    # 第 2 章：系统架构与接口契约
    {
        "code": "DEV-02-01",
        "chapter": "02-系统架构与接口契约",
        "title": "分层架构与职责单向依赖",
        "keywords": ["分层", "架构", "依赖", "模块", "解耦", "Controller", "Service", "Repository"],
        "summary": "按接口层（Route/CLI）→ 业务层（Service）→ 数据层（Repository/Model）单向依赖拆分，禁止循环引用与跨层直连数据库。",
    },
    {
        "code": "DEV-02-02",
        "chapter": "02-系统架构与接口契约",
        "title": "API 契约先行（Contract-First）规范",
        "keywords": ["API", "契约", "接口", "REST", "路径", "状态码", "Schema"],
        "summary": "先固化 Method + Path + 请求字段 + 响应字段 + 错误码，再并行推进代码实现、测试编写与文档产出。",
    },
    {
        "code": "DEV-02-03",
        "chapter": "02-系统架构与接口契约",
        "title": "技术选型与 ADR 架构决策记录",
        "keywords": ["选型", "ADR", "权衡", "技术栈", "决策", "替代方案"],
        "summary": "关键技术决策需说明背景、选定方案、核心理由与已知取舍（Trade-offs），不盲目堆砌重量级中间件。",
    },
    {
        "code": "DEV-02-04",
        "chapter": "02-系统架构与接口契约",
        "title": "统一错误模型与边界校验",
        "keywords": ["错误码", "异常", "校验", "边界", "入参", "结构化错误"],
        "summary": "系统边界处完成入参校验，对外返回包含 error_code、message 与必要 hint 的结构化错误，不泄露内部堆栈。",
    },
    # 第 3 章：模块化编码与可维护性
    {
        "code": "DEV-03-01",
        "chapter": "03-模块化编码与可维护性",
        "title": "函数粒度、参数上限与圈复杂度控制",
        "keywords": ["复杂度", "圈复杂度", "过长函数", "参数", "嵌套", "拆分", "代码质量"],
        "summary": "单个函数建议不超过 50 行、参数不超过 6 个、嵌套不超过 4 层、分支复杂度不超过 10，超限应拆分为纯函数辅助模块。",
    },
    {
        "code": "DEV-03-02",
        "chapter": "03-模块化编码与可维护性",
        "title": "类型标注、文档字符串与自解释命名",
        "keywords": ["类型标注", "docstring", "命名", "可读性", "注释", "规范"],
        "summary": "公开函数必须提供类型标注与简明文档字符串，说明前置条件与返回值契约，杜绝无意义单字母变量。",
    },
    {
        "code": "DEV-03-03",
        "chapter": "03-模块化编码与可维护性",
        "title": "配置外置与资源生命周期管理",
        "keywords": ["配置", "环境变量", "with", "上下文管理器", "连接", "资源泄漏"],
        "summary": "运行参数通过环境变量或配置对象注入；文件、网络连接与数据库会话必须使用上下文管理器确保释放。",
    },
    {
        "code": "DEV-03-04",
        "chapter": "03-模块化编码与可维护性",
        "title": "纯逻辑内核与外部 I/O 隔离",
        "keywords": ["纯函数", "IO隔离", "可测试性", "依赖注入", "解耦"],
        "summary": "将核心规则计算与外部网络/数据库 I/O 分离，使核心逻辑可在无外部依赖环境下通过单元测试快速验证。",
    },
    # 第 4 章：代码安全审查红线
    {
        "code": "DEV-04-01",
        "chapter": "04-代码安全审查红线",
        "title": "严禁硬编码密钥与敏感凭据（SEC-01）",
        "keywords": ["密钥", "硬编码", "API_KEY", "密码", "secret", "token", "SEC-01", "安全"],
        "summary": "生产密码、API Key、JWT Secret 必须来自环境变量或密钥管理服务；仅测试示例占位符可按豁免规则处理。",
    },
    {
        "code": "DEV-04-02",
        "chapter": "04-代码安全审查红线",
        "title": "防范 SQL 注入与命令注入（SEC-02 / SEC-03）",
        "keywords": ["SQL注入", "命令注入", "f-string", "shell=True", "subprocess", "SEC-02", "SEC-03"],
        "summary": "数据库查询一律使用参数化占位符；外部进程调用禁止 shell=True 且以列表传参，杜绝字符串拼接。",
    },
    {
        "code": "DEV-04-03",
        "chapter": "04-代码安全审查红线",
        "title": "禁止不安全动态执行与反序列化（SEC-04 / SEC-05）",
        "keywords": ["eval", "exec", "pickle", "yaml.load", "反序列化", "动态执行", "SEC-04", "SEC-05"],
        "summary": "禁止对不可信输入使用 eval/exec、pickle.loads 或不带 SafeLoader 的 yaml.load，改用 json / ast.literal_eval / yaml.safe_load。",
    },
    {
        "code": "DEV-04-04",
        "chapter": "04-代码安全审查红线",
        "title": "路径穿越、弱哈希与 TLS 校验红线（SEC-06 / SEC-08 / SEC-09）",
        "keywords": ["路径穿越", "弱哈希", "MD5", "SHA1", "TLS", "verify=False", "SEC-06", "SEC-08", "SEC-09"],
        "summary": "文件读取须校验 resolve() 后位于允许目录内；密码存储禁用 MD5/SHA1；HTTP 请求禁止关闭证书校验。",
    },
    {
        "code": "DEV-04-05",
        "chapter": "04-代码安全审查红线",
        "title": "异常处理规范与审查豁免口径（SEC-07 / SEC-10）",
        "keywords": ["异常", "except", "debug", "豁免", "误报", "SEC-07", "SEC-10", "审查"],
        "summary": "禁止裸 except 静默吞异常及生产开启 debug=True；明确测试目录、占位示例与注释行的豁免边界以防误报。",
    },
    # 第 5 章：测试策略与覆盖率设计
    {
        "code": "DEV-05-01",
        "chapter": "05-测试策略与覆盖率设计",
        "title": "测试金字塔与三类必测路径",
        "keywords": ["测试", "单元测试", "正常路径", "异常路径", "边界条件", "覆盖率"],
        "summary": "每个核心模块必须覆盖三类场景：正常路径（Happy Path）、异常与错误输入（Error Path）、极端与边界值（Boundary）。",
    },
    {
        "code": "DEV-05-02",
        "chapter": "05-测试策略与覆盖率设计",
        "title": "有效断言与拒绝空壳测试",
        "keywords": ["断言", "assert", "空测试", "测试质量", "预期输出"],
        "summary": "每个测试用例必须包含明确断言（校验返回值、状态码或异常类型），不得出现只调用不校验的空壳测试。",
    },
    {
        "code": "DEV-05-03",
        "chapter": "05-测试策略与覆盖率设计",
        "title": "确定性测试与消除脆弱依赖",
        "keywords": ["确定性", "sleep", "mock", "外部网络", "脆弱测试", "隔离"],
        "summary": "单元测试不得依赖真实外网或固定 time.sleep 等待，应通过依赖注入、本地夹具或固定时钟保证可重复执行。",
    },
    {
        "code": "DEV-05-04",
        "chapter": "05-测试策略与覆盖率设计",
        "title": "回归测试用例与误报防护集",
        "keywords": ["回归", "误报", "用例集", "evaluation", "修复验证"],
        "summary": "每次发现缺陷或误报后必须沉淀为回归测试用例，防止后续迭代重新引入同类问题。",
    },
    # 第 6 章：文档契约同步与交付规范
    {
        "code": "DEV-06-01",
        "chapter": "06-文档契约同步与交付规范",
        "title": "契约—代码—文档三方一致性校验",
        "keywords": ["一致性", "契约", "文档", "同步", "接口漏写", "对齐"],
        "summary": "交付前必须核验架构规格接口、代码路由实现与 README 文档三方一致，不得存在「写了文档没实现」或「实现了没文档」。",
    },
    {
        "code": "DEV-06-02",
        "chapter": "06-文档契约同步与交付规范",
        "title": "最小可复现部署文档四要素",
        "keywords": ["README", "部署", "启动命令", "环境变量", "依赖", "复现"],
        "summary": "项目 README 必须包含环境要求、安装依赖命令、启动与配置说明、以及至少 1 条可直接验证的测试或调用示例。",
    },
    {
        "code": "DEV-06-03",
        "chapter": "06-文档契约同步与交付规范",
        "title": "版本变更日志与已知限制透明化",
        "keywords": ["CHANGELOG", "版本", "已知限制", "边界", "透明度"],
        "summary": "使用 CHANGELOG 记录版本变化，并在 README 中如实列出已知限制与未实现项，不夸大系统能力。",
    },
    {
        "code": "DEV-06-04",
        "chapter": "06-文档契约同步与交付规范",
        "title": "多智能体交付卡与放行标准",
        "keywords": ["交付卡", "放行", "审批", "门禁", "交付标准"],
        "summary": "交付卡只汇总各门禁工具的确定性结果，任一门禁出现 blocker 或 needs_fix 时状态必须为 needs_fix，最终上线由人类开发者确认。",
    },
    # 第 7 章：常见工程反模式速查
    {
        "code": "DEV-07-01",
        "chapter": "07-常见工程反模式速查",
        "title": "跳过规格直接堆代码（先写后改陷阱）",
        "keywords": ["反模式", "跳过规格", "返工", "需求漂移"],
        "summary": "未明确输入输出与错误边界就生成代码，往往导致接口反复推翻、测试难以编写与模块耦合失控。",
    },
    {
        "code": "DEV-07-02",
        "chapter": "07-常见工程反模式速查",
        "title": "自写自审导致的漏洞盲区",
        "keywords": ["自写自审", "角色冲突", "盲区", "独立审查"],
        "summary": "同一角色同时负责写代码和审安全会天然偏向「放行」，必须将编写者与审查者拆分为独立智能体并用确定性工具把关。",
    },
    {
        "code": "DEV-07-03",
        "chapter": "07-常见工程反模式速查",
        "title": "伪造测试通过与虚构运行结果",
        "keywords": ["伪造测试", "幻觉", "诚信边界", "未运行"],
        "summary": "智能体在未真正执行测试命令时严禁宣称「所有测试已通过」，只能说明「已生成测试代码，待在目标环境运行验证」。",
    },
    {
        "code": "DEV-07-04",
        "chapter": "07-常见工程反模式速查",
        "title": "过度设计与无关依赖膨胀",
        "keywords": ["过度设计", "依赖", "精简", "标准库", "复杂度"],
        "summary": "能用语言标准库清晰解决的问题不引入重型第三方框架；所有新增依赖须锁定兼容版本区间。",
    },
]

_CODE_RE = re.compile(r"DEV-\d{2}-\d{2}", re.IGNORECASE)
_CHAP_RE = re.compile(r"(?:第?\s*0?(\d)\s*章|\bDEV-0?(\d)\b)", re.IGNORECASE)


def locate_guideline(query: str, limit: int = 3) -> dict:
    """按编号、章节或关键词检索工程方法论条目，返回 DEV-xx-xx 编号。"""
    q = (query or "").strip()
    if not q:
        raise ValueError("query 不能为空，请提供关键词、章节号或 DEV-xx-xx 编号")
    limit = max(1, min(int(limit), 7))

    # 1. 精确编号匹配
    code_hits = {m.upper() for m in _CODE_RE.findall(q)}
    # 2. 章节号匹配
    chap_nums = set()
    for m in _CHAP_RE.finditer(q):
        num = m.group(1) or m.group(2)
        if num:
            chap_nums.add(f"0{num}" if len(num) == 1 else num)

    tokens = [t.lower() for t in re.split(r"[\s,，、/|+]+", q) if t.strip()]

    scored: list[tuple[float, dict]] = []
    for item in TOPICS:
        score = 0.0
        code_upper = item["code"].upper()
        if code_upper in code_hits:
            score += 100.0
        if any(code_upper.startswith(f"DEV-{c}-") for c in chap_nums):
            score += 30.0

        title_l = item["title"].lower()
        summary_l = item["summary"].lower()
        kw_list = [k.lower() for k in item["keywords"]]

        for tok in tokens:
            if tok == code_upper.lower():
                score += 100.0
            if any(tok == kw for kw in kw_list):
                score += 18.0
            elif any(tok in kw or kw in tok for kw in kw_list):
                score += 10.0
            if tok in title_l:
                score += 12.0
            if tok in summary_l:
                score += 5.0

        # 标题相似度兜底
        sim = difflib.SequenceMatcher(None, q.lower(), title_l).ratio()
        if sim >= 0.35:
            score += sim * 15.0

        if score > 0:
            scored.append((round(score, 2), item))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["code"]))
    top = [
        {
            "code": item["code"],
            "chapter": item["chapter"],
            "title": item["title"],
            "summary": item["summary"],
            "score": sc,
        }
        for sc, item in scored[:limit]
    ]

    if not top:
        return {
            "query": q,
            "matched": 0,
            "results": [],
            "summary": f"未在工程方法论知识库中命中与「{q}」相关的条目，请按通用工程实践处理，不得虚构 DEV 编号。",
        }

    codes = "、".join(r["code"] for r in top)
    return {
        "query": q,
        "matched": len(top),
        "results": top,
        "summary": f"命中 {len(top)} 条工程规范：{codes}（引用时请带完整 DEV-xx-xx 编号）。",
    }
