# LangChain Project Env

基于 LangChain 和 LangGraph 的 AI Agent 开发学习项目。

## 项目简介

本项目是一个 AI Agent 开发的学习和实践项目，主要使用 LangChain、LangGraph 框架，结合通义千问、智谱 AI 等大模型，实现了多种 Agent 应用和功能模块。

## 主要功能

- **基础 Agent 示例**：包含 30+ 个从简单到复杂的 Agent 实现示例
- **多 Agent 协作**：多 Agent 系统架构探索
- **RAG 应用**：基于向量数据库的检索增强生成
- **工具集成**：自定义工具、邮件发送、联网搜索等
- **记忆管理**：短期记忆、长期记忆、多会话隔离等
- **Text-to-SQL**：自然语言查询数据库

## 技术栈

- **核心框架**：LangChain、LangGraph
- **大模型**：通义千问 (qwen3.5-plus)、智谱 AI
- **向量数据库**：Milvus
- **开发语言**：Python 3.10+

## 项目结构

```
langchain_project_env/
├── src/
│   ├── agent/                 # Agent 核心代码
│   │   ├── my_agent01.py      # 基础 Agent 示例
│   │   ├── my_agent02.py      # 进阶 Agent 示例
│   │   ├── simple_demo*.py    # 系列示例代码 (1-31)
│   │   ├── tools/             # 自定义工具
│   │   ├── utils/             # 工具函数
│   │   ├── MultiAgent/        # 多 Agent 协作
│   │   └── ...
│   └── test_llm/              # 测试代码
├── pyproject.toml             # 项目配置
├── requirements.txt           # 依赖列表
└── README.md                  # 项目说明
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/heyk-mc/langchain-project-env.git
cd langchain_project_env
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate     # Windows
```

### 3. 安装依赖

```bash
pip install -e .
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env` 并填写 API 密钥：

```bash
# .env 文件
ALIBABA_API_KEY=your_alibaba_api_key
ALIBABA_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
ZHIPU_API_KEY=your_zhipu_api_key
```

### 5. 运行示例

```bash
python src/agent/my_agent01.py
```

## 示例代码说明

| 文件 | 说明 |
|------|------|
| `my_agent01.py` | 基础 Agent 示例 |
| `my_agent02.py` | 进阶 Agent 示例 |
| `simple_demo*.py` | 系列示例 (1-31) |
| `AI 文档助手综合实战.py` | AI 文档助手实战 |
| `text_sql_agent.py` | Text-to-SQL Agent |
| `MultiAgent/` | 多 Agent 协作系统 |

## 开发环境

- Python 3.10+
- 推荐 IDE：VS Code、PyCharm

## 依赖

主要依赖见 `pyproject.toml`：

- langgraph >= 1.0.0
- python-dotenv >= 1.0.1

## License

MIT

## Author

heyk-mc

---

*项目持续更新中...*
