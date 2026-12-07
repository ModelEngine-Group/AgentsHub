"""主流技术栈模板与工程基线清单。"""

from __future__ import annotations

STACKS: dict[str, dict] = {
    "python-fastapi": {
        "id": "python-fastapi",
        "name": "Python FastAPI 后端服务",
        "aliases": ["fastapi", "python-api", "py-fastapi", "python后端"],
        "language": "Python 3.11+",
        "framework": "FastAPI + Pydantic v2 + Uvicorn",
        "test_framework": "pytest + httpx",
        "recommended_layout": [
            "app/main.py",
            "app/api/routes/",
            "app/schemas/",
            "app/services/",
            "app/repositories/",
            "tests/",
        ],
        "security_baseline": [
            "环境变量注入敏感配置（pydantic-settings）",
            "ORM / 参数化查询防止 SQL 注入",
            "输入输出全部通过 Pydantic Schema 校验",
            "生产环境关闭 reload 与全量 CORS 通配",
        ],
        "best_for": "中小型 REST API、AI 应用后端、微服务接口层",
    },
    "python-cli-lib": {
        "id": "python-cli-lib",
        "name": "Python 工程库 / CLI 工具",
        "aliases": ["python", "python-cli", "cli", "python库"],
        "language": "Python 3.10+",
        "framework": "argparse / Typer + dataclass",
        "test_framework": "unittest / pytest",
        "recommended_layout": [
            "src/<pkg>/__init__.py",
            "src/<pkg>/core.py",
            "src/<pkg>/cli.py",
            "tests/",
            "pyproject.toml",
        ],
        "security_baseline": [
            "外部命令调用使用列表参数且禁止 shell=True",
            "路径操作使用 Path.resolve() 并校验边界目录",
            "禁用 pickle/eval 解析不可信输入",
        ],
        "best_for": "数据处理工具、自动化脚本、MCP 服务、SDK",
    },
    "ts-node-express": {
        "id": "ts-node-express",
        "name": "TypeScript Node.js 后端服务",
        "aliases": ["node", "express", "nestjs", "ts-backend", "typescript后端"],
        "language": "TypeScript 5.x (Node 20+)",
        "framework": "Express / Fastify + Zod",
        "test_framework": "Vitest / Jest + Supertest",
        "recommended_layout": [
            "src/index.ts",
            "src/routes/",
            "src/controllers/",
            "src/services/",
            "src/validators/",
            "tests/",
        ],
        "security_baseline": [
            "请求体经 Zod/Joi 严格校验",
            "使用 helmet 设置安全响应头并限制请求体大小",
            "禁止拼接 SQL 或使用 child_process.exec 拼接用户输入",
        ],
        "best_for": "前后端同构团队、BFF 网关、实时 Web 服务",
    },
    "ts-react-web": {
        "id": "ts-react-web",
        "name": "TypeScript React/Vue 前端工程",
        "aliases": ["react", "vue", "frontend", "web前端", "vite"],
        "language": "TypeScript 5.x",
        "framework": "React 18 / Vue 3 + Vite",
        "test_framework": "Vitest + Testing Library",
        "recommended_layout": [
            "src/main.tsx",
            "src/pages/",
            "src/components/",
            "src/api/",
            "src/stores/",
            "tests/",
        ],
        "security_baseline": [
            "禁止将后端密钥或管理员 Token 写入前端环境变量",
            "避免未清洗的 dangerouslySetInnerHTML / v-html",
            "统一 API 客户端处理超时与错误态",
        ],
        "best_for": "管理后台、交互式 Web 应用、数据看板",
    },
    "go-gin": {
        "id": "go-gin",
        "name": "Go Gin 高并发服务",
        "aliases": ["go", "golang", "gin", "go后端"],
        "language": "Go 1.22+",
        "framework": "Gin + GORM / sqlc",
        "test_framework": "go test + httptest",
        "recommended_layout": [
            "cmd/server/main.go",
            "internal/handler/",
            "internal/service/",
            "internal/repo/",
            "internal/model/",
        ],
        "security_baseline": [
            "显式处理全部 error 返回值，禁止静默忽略",
            "使用预编译语句（sqlc / GORM 占位符）防注入",
            "HTTP Server 显式设置 ReadHeaderTimeout 与 IdleTimeout",
        ],
        "best_for": "高并发网关、云原生基础设施、低延迟后台服务",
    },
}


def resolve_stack(name: str) -> dict | None:
    """按 ID 或别名查找技术栈，未命中返回 None。"""
    key = (name or "").strip().lower()
    if not key:
        return None
    if key in STACKS:
        return STACKS[key]
    for item in STACKS.values():
        if key in [a.lower() for a in item["aliases"]] or key in item["name"].lower():
            return item
    return None


def list_stacks() -> list[dict]:
    """返回全部推荐技术栈摘要列表。"""
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "language": s["language"],
            "framework": s["framework"],
            "test_framework": s["test_framework"],
            "best_for": s["best_for"],
            "recommended_layout": s["recommended_layout"],
            "security_baseline": s["security_baseline"],
        }
        for s in STACKS.values()
    ]
