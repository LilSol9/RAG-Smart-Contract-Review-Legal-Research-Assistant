# 智能合同审查与法律检索助手

基于 RAG、混合检索与结构化规则引擎的 AI 法律系统，为法务、律师及企业用户提供可追溯、可解释、可落地的合同审查建议与法律问答服务。

## 🏗 系统架构

```
用户提问 → 意图识别 (BERT) →
  第一级：Redis 缓存命中 → 直接返回 (<50ms)
  第二级：MySQL 全文检索 + BM25 → 高置信度 (>0.85) 直接返回
  第三级：Milvus 稠密向量检索 (BGE-M3)
  第四级：BGE-Reranker 精排 → Top-K 返回 →
  CoT 提示词拼接 → GLM-5 生成回答 → 缓存结果 → 写入日志
```

## 🚀 快速开始

### 环境要求

- Python 3.11+
- Docker 与 Docker Compose
- NVIDIA GPU（可选，用于加速 ML 推理）

### 安装步骤

```bash
# 1. 进入项目目录
cd 智能合同审查与法律检索助手

# 2. 复制环境配置
cp .env.example .env
# 编辑 .env 填入智谱 AI 的 API Key

# 3. 启动基础设施（MySQL、Redis、Milvus）
docker compose up -d mysql redis etcd minio milvus-standalone

# 4. 安装 Python 依赖
pip install -r requirements.txt

# 5. 初始化数据库
python scripts/init_db.py

# 6. 启动 API 服务
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

### API 接口列表

| 方法 | 路径 | 说明 |
|--------|------|-------------|
| GET | `/api/v1/health` | 健康检查 |
| GET | `/api/v1/ready` | 就绪探针（检查所有依赖服务） |
| GET | `/api/v1/metrics` | Prometheus 监控指标 |
| POST | `/api/v1/contract/review` | 上传合同并执行完整审查 |
| POST | `/api/v1/contract/parse` | 仅解析合同（不执行风险分析） |
| GET | `/api/v1/contract/{id}` | 获取合同详情 |
| GET | `/api/v1/contract/{id}/risks` | 获取合同风险发现 |
| POST | `/api/v1/qa/ask` | 法律问答 |
| POST | `/api/v1/qa/stream` | 流式问答 (SSE) |
| POST | `/api/v1/knowledge/search` | 搜索知识库 |
| POST | `/api/v1/knowledge/ingest` | 导入法律文档 |
| GET | `/api/v1/knowledge/stats` | 知识库统计信息 |
| POST | `/api/v1/eval/run` | 运行 RAGAS 评估 |
| GET | `/api/v1/eval/results/{run_id}` | 获取评估结果 |

## 📁 项目结构

```
├── config/             # 配置（系统设置、风险规则）
├── src/                # 应用源码
│   ├── api/            # FastAPI 路由与依赖注入
│   ├── core/           # 基础设施（数据库、Redis、Milvus、LLM）
│   ├── models/         # SQLAlchemy 数据模型
│   ├── schemas/        # Pydantic 请求/响应结构体
│   ├── services/       # 业务逻辑服务
│   ├── prompts/        # 大模型提示词模板
│   └── utils/          # 工具函数（文本处理、哈希、日志、指标）
├── scripts/            # 命令行工具（初始化、导入、评估、训练）
├── tests/              # 测试套件
└── data/               # 数据目录（知识库、合同、模型）
```

## 🧪 运行测试

```bash
# 运行所有测试
pytest -v

# 带覆盖率报告
pytest --cov=src --cov-report=term-missing
```

## 🔧 核心技术

- **RAG 检索链路**：LangChain、BGE-M3 向量模型、BGE-Reranker 精排、Milvus 向量库
- **大语言模型**：GLM-5（通过智谱 AI API）
- **OCR 识别**：PaddleOCR（扫描件文字提取）
- **质量评估**：RAGAS（忠实度、相关性、精度、召回率）
- **基础设施**：MySQL 8.0、Redis 7、Milvus 2.4、Docker Compose
- **可观测性**：结构化日志、Prometheus 监控指标

## 📄 许可证

MIT
