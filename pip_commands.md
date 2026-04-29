# LangChain AI 应用开发 - Pip 配置指令

## 基础安装

```bash
# 安装 LangChain 核心库
pip install langchain

# 安装 LangChain 社区扩展
pip install langchain-community

# 安装 LangChain 核心（新版本拆分）
pip install langchain-core
```

## LLM 提供商集成

```bash
# OpenAI
pip install langchain-openai

# Anthropic (Claude)
pip install langchain-anthropic

# Google (Gemini)
pip install langchain-google-genai

# 智谱 AI
pip install langchain-zhipuai

# 阿里云通义千问
pip install langchain-community dashscope
```

## 向量数据库

```bash
# Chroma
pip install chromadb

# FAISS
pip install faiss-cpu  # CPU 版本
pip install faiss-gpu  # GPU 版本

# Pinecone
pip install pinecone-client

# Qdrant
pip install qdrant-client
```

## 文档加载器

```bash
# PDF 处理
pip install pypdf

# Word 文档
pip install python-docx

# Excel
pip install openpyxl

# 网页爬取
pip install beautifulsoup4 requests

# 通用文档加载
pip install unstructured
```

## 文本分割和嵌入

```bash
# 文本分割工具
pip install tiktoken  # OpenAI tokenizer

# 句子分割
pip install sentence-transformers
```

## 其他常用工具

```bash
# 环境变量管理
pip install python-dotenv

# HTTP 请求
pip install httpx

# 异步支持
pip install aiohttp

# 数据验证
pip install pydantic
```

## 开发工具

```bash
# LangSmith（调试追踪）
pip install langsmith

# LangServe（API 部署）
pip install langserve

# Streamlit（快速 UI）
pip install streamlit
```

## 一键安装常用组合

```bash
# 基础开发环境
pip install langchain langchain-openai langchain-community python-dotenv chromadb tiktoken

# 完整开发环境
pip install langchain langchain-openai langchain-community langchain-core \
    chromadb faiss-cpu pypdf python-dotenv tiktoken streamlit langsmith
```

## Pip 配置优化

```bash
# 使用国内镜像加速（清华源）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple langchain

# 永久配置镜像源
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 升级 pip
pip install --upgrade pip

# 查看已安装包
pip list

# 导出依赖
pip freeze > requirements.txt

# 从文件安装
pip install -r requirements.txt
```
