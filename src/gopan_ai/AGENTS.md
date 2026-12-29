## 项目说明
1. 一个基于python fastapi的企业级agent项目,主要处理向量库,知识库和大模型的交互
## 结构说明
gopan_ai/
├── pyproject.toml              # 项目配置 (依赖 / 构建后端 / 入口脚本)
└── src/                        # 源码根目录 (src-layout)
    └── gopan_ai/               # 唯一的顶层包 (安装名 gopan-ai)
        ├── api/                # 【接口层】处理 HTTP 请求/响应
        │   ├── v1/             # API 版本控制
        │   │   ├── endpoints/  # 具体业务路由 (Controller)
        │   │   │   ├── chat.py     # AI 问答接口
        │   │   │   ├── document.py # 文档解析与入库接口
        │   │   │   └── agent.py    # 复杂 Agent 编排接口
        │   │   └── router.py   # 聚合所有 v1 路由
        │   └── deps.py         # 接口层专属依赖 (如获取当前用户、DB Session)
        ├── core/               # 【核心配置层】全局配置与基础组件
        │   ├── config.py       # Pydantic Settings 加载环境变量
        │   ├── security.py     # Ed25519 验签逻辑、内部防伪校验
        │   └── exceptions.py   # 自定义异常 (如模型超时、向量检索失败)
        ├── middleware/         # 【中间件层】全局拦截
        │   ├── auth_middleware.py     # 内部服务签名校验 (防重放、防篡改)
        │   └── logging_middleware.py  # 结构化日志与链路追踪 (Trace ID)
        ├── models/             # 【数据模型层】ORM 模型 (如 SQLAlchemy)
        │   └── document.py     # 文档元数据表结构
        ├── schemas/            # 【数据契约层】Pydantic 模型 (DTO)
        │   ├── chat.py         # 请求体/响应体定义 (如 ChatRequest, ChatResponse)
        │   └── common.py       # 通用响应包装 (如统一返回 code, msg, data)
        ├── services/           # 【业务逻辑层】核心代码 (Service Layer)
        │   ├── ai/             # AI 能力封装
        │   │   ├── llm_client.py  # 调用 vLLM / OpenAI 的客户端
        │   │   ├── embedding.py   # 文本向量化服务
        │   │   └── agent.py       # 多轮会话状态与工具调用逻辑
        │   ├── rag/            # RAG 核心逻辑
        │   │   ├── retriever.py   # 向量数据库检索 (如 Milvus/Qdrant)
        │   │   └── reranker.py    # 重排序逻辑
        │   └── document_service.py  # 文档解析、分块、入库业务
        ├── repositories/       # 【数据访问层】DAO (数据库/向量库操作)
        │   ├── vector_repo.py  # 向量数据库 CRUD
        │   └── user_repo.py    # 用户权限/文件归属关系查询
        ├── __init__.py         # 包初始化 (保持为空，不放业务代码)
        └── main.py             # 应用入口 (初始化 FastAPI, 注册中间件/路由)
## 代码约束
1. 实体使用pydantic风格
2. 修改代码必须告知所有改动,并且只修改相关内容,非相关内容可以告知
3. 修改代码前需要和我确认修改方案,我会告知修改范围,确认后才能继续修改,不可主动自行修改