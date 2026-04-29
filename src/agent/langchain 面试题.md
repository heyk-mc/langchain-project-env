# LangChain AI 应用开发面试题汇总

> 基于项目知识点 + 网络面试题整理  
> **频率说明：** ⭐⭐⭐ 高频 | ⭐⭐ 中频 | ⭐ 低频

---

## 目录

1. [LangChain 基础概念](#1-langchain-基础概念)
2. [Prompt 与 Chain](#2-prompt 与-chain)
3. [RAG 检索增强生成](#3-rag 检索增强生成)
4. [Embedding 与向量数据库](#4-embedding 与向量数据库)
5. [Memory 记忆管理](#5-memory 记忆管理)
6. [Agent 与 Tool](#6-agent 与-tool)
7. [生产实践与优化](#7-生产实践与优化)
8. [手写代码题](#8-手写代码题)

---

## 1. LangChain 基础概念

### ⭐⭐⭐ 1. LangChain 是什么？核心组件有哪些？

**参考答案：**

LangChain 是一个用于开发大语言模型（LLM）应用的框架，核心目标是让 LLM 能够：
- 连接外部数据源
- 与用户进行有状态的对话
- 调用外部工具执行任务

**六大核心组件：**

| 组件 | 作用 | 示例 |
|------|------|------|
| **LLM** | 大模型接口 | `ChatOpenAI`, `ChatQwen` |
| **Prompt** | 提示词模板 | `ChatPromptTemplate` |
| **Chain** | 链式调用 | `prompt | llm | parser` |
| **Memory** | 对话记忆 | `ConversationSummaryMemory` |
| **Tool** | 外部工具 | 搜索 API、计算器 |
| **Agent** | 智能体 | 自主规划任务 |

---

### ⭐⭐ 2. LangChain Expression Language (LCEL) 是什么？有什么优势？

**参考答案：**

LCEL 是 LangChain 的表达式语言，使用 `|` 符号串联组件。

```python
# LCEL 写法
chain = prompt | llm | parser

# 传统写法（已过时）
chain = LLMChain(llm=llm, prompt=prompt)
```

**优势：**
1. **简洁**：一行代码构建复杂流程
2. **流式支持**：自动支持 `stream()` 调用
3. **异步支持**：自动支持 `ainvoke()` 异步调用
4. **类型安全**：编译器可以检查输入输出类型

---

### ⭐ 3. Runnable 接口在 LangChain 中有什么作用？

**参考答案：**

Runnable 是 LangChain 的统一接口，所有组件都实现它：

```python
from langchain_core.runnables import Runnable

# 所有组件都有这些方法
component.invoke(input)      # 同步调用
component.ainvoke(input)     # 异步调用
component.stream(input)      # 流式输出
component.batch(inputs)      # 批量处理
```

**好处：** 任意组件可以像乐高一样自由拼接。

---

## 2. Prompt 与 Chain

### ⭐⭐⭐ 4. 如何设计一个好的 Prompt 模板？

**参考答案：**

**好 Prompt 的要素：**

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}，擅长{expertise}。请用{tone}的语气回答。"),
    ("human", "{input}")
])
```

**设计原则（CRISPE）：**
- **C**ontext：给出背景信息
- **R**ole：指定角色身份
- **I**nstruction：明确指令
- **S**tyle：指定输出风格
- **P**arameters：限定参数（如字数）
- **E**xample：提供示例（可选）

---

### ⭐⭐ 5. Chain 中的 `|` 符号是如何工作的？

**参考答案：**

`|` 是 Python 运算符重载，实现数据管道：

```python
# 原理示意
chain = A | B | C

# 等价于
def chain(input):
    result_a = A.invoke(input)
    result_b = B.invoke(result_a)
    result_c = C.invoke(result_b)
    return result_c
```

**数据流向：** 上一个组件的输出 → 下一个组件的输入

---

### ⭐⭐ 6. RunnablePassthrough 有什么用？

**参考答案：**

`RunnablePassthrough` 原样传递输入，常用于扩展字段：

```python
from langchain_core.runnables import RunnablePassthrough

# 场景：在输入中添加额外数据
chain = (
    RunnablePassthrough.assign(
        history=lambda x: get_history(x["user_id"])
    )
    | prompt
    | llm
)

# 输入：{"user_id": "123", "input": "问题"}
# 输出：{"user_id": "123", "input": "问题", "history": "..."}
```

---

## 3. RAG 检索增强生成

### ⭐⭐⭐ 7. 请解释 RAG 的工作原理和完整流程

**参考答案：**

RAG（Retrieval-Augmented Generation）= 检索 + 生成

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  文档加载   │ →   │  文本分割   │ →   │  向量化     │
└─────────────┘     └─────────────┘     └─────────────┘
                           ↓
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  生成回答   │ ←   │  检索片段   │ ←   │  向量搜索   │
└─────────────┘     └─────────────┘     └─────────────┘
```

**代码流程：**

```python
# 1. 准备阶段
docs = loader.load()                          # 加载文档
splits = splitter.split_documents(docs)       # 分割
vectorstore = Chroma.from_documents(splits, embeddings)  # 存入向量库

# 2. 检索阶段
retriever = vectorstore.as_retriever()
relevant_docs = retriever.invoke("用户问题")

# 3. 生成阶段
prompt = ChatPromptTemplate.from_template(
    "基于以下上下文回答问题：{context}\n问题：{question}"
)
chain = prompt | llm
response = chain.invoke({"context": relevant_docs, "question": "用户问题"})
```

---

### ⭐⭐⭐ 8. 文本分割的 chunk_size 和 chunk_overlap 如何设置？

**参考答案：**

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # 每片 1000 字符
    chunk_overlap=100,    # 重叠 100 字符
)
```

**设置原则：**

| 场景 | chunk_size | chunk_overlap | 原因 |
|------|------------|---------------|------|
| 精确问答 | 200-500 | 50-100 | 片段小，定位准 |
| 总结概括 | 800-1500 | 100-200 | 需要完整语义 |
| 代码检索 | 50-100 行 | 10-20 行 | 按代码结构分割 |

**经验法则：**
- `chunk_size` = 500-1000 字符（平衡精度和上下文）
- `chunk_overlap` = chunk_size 的 10%-20%

---

### ⭐⭐ 9. 如何提升 RAG 的检索质量？

**参考答案：**

**常见问题：** 检索到的内容不相关

**解决方案：**

1. **混合搜索（Hybrid Search）**
   ```python
   # 向量搜索 + 关键词搜索
   retriever = vectorstore.as_retriever(
       search_type="mmr",  # 多样性检索
       search_kwargs={"k": 5, "lambda_mult": 0.5}
   )
   ```

2. **查询重写（Query Rewriting）**
   ```python
   # 把模糊问题转为精确查询
   # "它怎么用？" → "Python 的 requests 库使用方法"
   ```

3. **重排序（Re-ranking）**
   ```python
   # 先用快速检索召回 50 条
   # 再用 Cross-Encoder 精排取前 5 条
   ```

4. **多查询检索（Multi-Query Retrieval）**
   ```python
   # LLM 生成 5 个不同角度提问
   # 分别检索后合并结果
   ```

---

### ⭐ 10. 如何评估 RAG 系统的效果？

**参考答案：**

**评估指标（RAGAS 框架）：**

| 指标 | 含义 | 如何计算 |
|------|------|----------|
| **Faithfulness** | 忠实度 | 回答是否基于上下文 |
| **Answer Relevancy** | 相关性 | 回答是否切题 |
| **Context Precision** | 上下文精度 | 正确内容是否排前面 |
| **Context Recall** | 上下文召回率 | 是否检出了正确内容 |

**代码示例：**

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

result = evaluate(
    dataset=test_data,
    metrics=[faithfulness, answer_relevancy]
)
print(result)
```

---

## 4. Embedding 与向量数据库

### ⭐⭐⭐ 11. Embedding 是什么？如何选择 Embedding 模型？

**参考答案：**

Embedding 将文本转为向量（数字列表），让计算机能"理解"语义。

```python
# "猫" → [0.1, 0.8, 0.3, ...] 1024 维向量
# "狗" → [0.2, 0.7, 0.4, ...] 相近（都是宠物）
# "汽车" → [0.9, 0.1, 0.2, ...] 较远（交通工具）
```

**常见模型对比：**

| 模型 | 维度 | 适用场景 |
|------|------|----------|
| text-embedding-3-large | 3072 | 高精度场景 |
| text-embedding-3-small | 1536 | 性价比场景 |
| BGE-Large | 1024 | 中文优化 |
| Nomic-Embed | 768 | 开源免费 |

---

### ⭐⭐ 12. 常见的向量数据库有哪些？如何选择？

**参考答案：**

| 向量库 | 特点 | 适用场景 |
|--------|------|----------|
| **Chroma** | 轻量、易部署 | 开发测试、小规模 |
| **Milvus** | 功能全、性能好 | 生产环境、中等规模 |
| **Pinecone** | 全托管 SaaS | 不想运维 |
| **Qdrant** | 支持复杂过滤 | 需要标量过滤 |
| **pgvector** | PostgreSQL 扩展 | 已有 PG 架构 |

**选择建议：**
- 开发测试 → Chroma
- 生产环境 → Milvus / Pinecone
- 需要复杂过滤 → Qdrant
- 已有 PostgreSQL → pgvector

---

### ⭐⭐ 13. 什么是 ANN 近似最近邻搜索？

**参考答案：**

ANN（Approximate Nearest Neighbor）= 牺牲一点精度换取速度。

**精确搜索 vs 近似搜索：**

```
精确搜索：比较所有向量 → 100% 准确，但 O(n) 慢
近似搜索：只比较部分向量 → 99% 准确，但 O(log n) 快
```

**常见算法：**

| 算法 | 原理 | 特点 |
|------|------|------|
| **HNSW** | 图结构导航 | 速度快，内存占用高 |
| **IVF** | 向量量化聚类 | 平衡速度和内存 |
| **Flat** | 暴力搜索 | 最准确但最慢 |

---

### ⭐ 14. 什么是混合搜索（Hybrid Search）？

**参考答案：**

混合搜索 = 向量搜索 + 关键词搜索

```python
# 向量搜索：找语义相似的
# "手机" → 能搜到 "iPhone"（语义相关）

# 关键词搜索：找精确匹配的
# "iPhone 15" → 必须包含 "iPhone 15"

# 混合搜索：两者结果加权合并
```

**代码示例：**

```python
from langchain.retrievers import EnsembleRetriever
from langchain_community.vectorstores import Chroma

# 向量检索器
vector_retriever = chroma.as_retriever(search_kwargs={"k": 5})

# BM25 关键词检索器
bm25_retriever = BM25Retriever.from_documents(docs)

# 混合
ensemble = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.3, 0.7]  # 向量搜索权重更高
)
```

---

## 5. Memory 记忆管理

### ⭐⭐⭐ 15. LangChain 有哪些 Memory 类型？有什么区别？

**参考答案：**

| Memory 类型 | 存储方式 | 优点 | 缺点 |
|------------|---------|------|------|
| **ConversationBufferMemory** | 存储所有原始对话 | 保留完整细节 | 太长会超出 token 限制 |
| **ConversationBufferWindowMemory** | 只保留最近 K 轮 | 控制长度 | 丢失早期对话 |
| **ConversationSummaryMemory** | 用 LLM 总结摘要 | 长度稳定 | 可能丢失细节 |
| **ConversationSummaryBufferMemory** | 摘要 + 缓冲混合 | 平衡效果好 | 实现复杂 |

**推荐使用：** 长对话用 `ConversationSummaryMemory`

---

### ⭐⭐ 16. 如何实现多会话隔离（多租户）？

**参考答案：**

**方案：用 session_id 区分不同会话**

```python
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# 全局存储
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 封装带记忆的链
chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# 调用时指定 session_id
response = chain.invoke(
    {"input": "问题"},
    config={"configurable": {"session_id": "user_123"}}
)
```

**生产环境：** 用 Redis 代替内存字典

---

### ⭐ 17. 如何用 Redis 持久化对话历史？

**参考答案：**

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

def get_session_history(user_id: str, session_id: str):
    key = f"chat:{user_id}:{session_id}"
    return RedisChatMessageHistory(
        session_id=key,
        url="redis://localhost:6379"
    )

# 配置多参数
from langchain_core.runnables import ConfigurableFieldSpec

chain = RunnableWithMessageHistory(
    chain,
    get_session_history=get_session_history,
    history_factory_config=[
        ConfigurableFieldSpec(id="user_id", annotation=str),
        ConfigurableFieldSpec(id="session_id", annotation=str),
    ]
)
```

---

## 6. Agent 与 Tool

### ⭐⭐⭐ 18. 什么是 Agent？如何自定义 Tool？

**参考答案：**

**Agent = LLM + Tools + 规划能力**

**自定义 Tool：**

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘法"""
    return a * b

@tool
def search(query: str) -> str:
    """联网搜索最新信息"""
    return search_api.run(query)

# 绑定到模型
model = ChatOpenAI()
llm_with_tools = model.bind_tools([multiply, search])
```

**Agent 调用流程：**
1. 用户提问
2. LLM 分析需要什么工具
3. 调用工具获取结果
4. 结合结果生成回答

---

### ⭐⭐ 19. ReAct Agent 的工作原理是什么？

**参考答案：**

ReAct = **Re**asoning + **Act**ing

**思维链过程：**

```
用户：今天北京天气如何？

Agent 思考过程：
1. Thought: 我需要查询天气信息
2. Action: 调用 weather_api，参数 {"city": "北京"}
3. Observation: {"temp": 25, "condition": "晴"}
4. Thought: 我有了答案
5. Final Answer: 今天北京天气晴朗，气温 25 度
```

**代码实现：**

```python
from langchain.agents import create_react_agent, AgentExecutor

agent = create_react_agent(model, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)
result = executor.invoke({"input": "用户问题"})
```

---

### ⭐ 20. 如何处理 Agent 调用失败的情况？

**参考答案：**

**常见失败模式：**

| 问题 | 解决方案 |
|------|----------|
| 工具参数错误 | 添加参数验证 |
| 工具超时 | 设置 timeout + 重试 |
| 无限循环调用 | 设置最大迭代次数 |
| 调用错误工具 | 改进工具描述 |

**代码示例：**

```python
from langchain.agents import AgentExecutor

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,        # 最多 5 次迭代
    handle_parsing_errors=True,  # 处理解析错误
    early_stopping_method="force"  # 超时强制停止
)
```

---

## 7. 生产实践与优化

### ⭐⭐⭐ 21. RAG 系统响应慢如何优化？

**参考答案：**

**优化方向：**

| 层面 | 方案 | 效果 |
|------|------|------|
| **检索** | 使用 HNSW 索引 | 10x 加速 |
| **检索** | 减少 k 值（检索数量） | 线性加速 |
| **生成** | 使用流式输出 | 首字延迟 < 500ms |
| **生成** | 使用小模型生成 | 2-5x 加速 |
| **缓存** | 缓存 embedding | 避免重复计算 |
| **缓存** | 缓存 LLM 响应 | 相同问题直接返回 |

**代码示例 - 缓存：**

```python
from langchain.globals import set_llm_cache
from langchain.cache import InMemoryCache, RedisCache

# 内存缓存（开发）
set_llm_cache(InMemoryCache())

# Redis 缓存（生产）
set_llm_cache(RedisCache(redis_url="redis://localhost:6379"))
```

---

### ⭐⭐ 22. 如何监控和调试 LangChain 应用？

**参考答案：**

**监控方案：**

| 工具 | 功能 |
|------|------|
| **LangSmith** | 官方追踪平台 |
| **Phoenix** | 开源可观测性 |
| **Arize** | 企业级监控 |

**LangSmith 配置：**

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_key"
os.environ["LANGCHAIN_PROJECT"] = "my-project"

# 所有链自动追踪
```

**调试技巧：**

```python
# 打印详细日志
from langchain.globals import set_debug
set_debug(True)

# 查看中间结果
chain = prompt | llm | parser
result = chain.invoke(input, config={"callbacks": [debug_handler]})
```

---

### ⭐ 23. 如何降低 RAG 系统的成本？

**参考答案：**

**成本构成：**
- Embedding API 调用
- LLM API 调用
- 向量数据库存储

**优化方案：**

| 方案 | 节省幅度 |
|------|----------|
| 缓存 embedding 结果 | 30%-50% |
| 使用小模型 embedding | 50%-80% |
| 检索结果重排序 | 减少 LLM token |
| 流式输出 | 减少无效生成 |
| 批量处理 | 降低 API 调用次数 |

---

## 8. 手写代码题

### ⭐⭐⭐ 24. 手写一个完整的 RAG 流程

**参考答案：**

```python
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 1. 加载文档
loader = TextLoader("document.txt")
docs = loader.load()

# 2. 分割文档
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
splits = splitter.split_documents(docs)

# 3. 创建向量库
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(splits, embeddings)

# 4. 创建检索器
retriever = vectorstore.as_retriever()

# 5. 构建 RAG 链
prompt = ChatPromptTemplate.from_template(
    "基于以下上下文回答问题：\n{context}\n\n问题：{question}"
)

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI()
    | StrOutputParser()
)

# 6. 调用
response = rag_chain.invoke("问题内容")
```

---

### ⭐⭐ 25. 实现一个带记忆的问答链

**参考答案：**

```python
from langchain_classic.memory import ConversationSummaryMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 1. 初始化记忆
memory = ConversationSummaryMemory(
    llm=ChatOpenAI(),
    return_messages=True,
    memory_key="chat_history"
)

# 2. 构建提示
prompt = ChatPromptTemplate.from_messages([
    ("system", "基于历史对话回答问题：{chat_history}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# 3. 构建链
chain = (
    RunnablePassthrough.assign(
        history=lambda x: memory.load_memory_variables({})["chat_history"]
    )
    | prompt
    | ChatOpenAI()
    | StrOutputParser()
)

# 4. 调用并保存记忆
response = chain.invoke({"input": "问题"})
memory.save_context({"input": "问题"}, {"output": response})
```

---

### ⭐ 26. 实现多工具调用的 Agent

**参考答案：**

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage

# 1. 定义工具
@tool
def search(query: str) -> str:
    """搜索信息"""
    return f"搜索结果：{query}"

@tool
def calculator(expr: str) -> float:
    """计算表达式"""
    return eval(expr)

# 2. 绑定工具
model = ChatOpenAI()
llm_with_tools = model.bind_tools([search, calculator])

# 3. 执行
query = "计算 25*48，然后搜索结果"
messages = [HumanMessage(content=query)]

# 获取工具调用
ai_msg = llm_with_tools.invoke(messages)

# 执行工具
for tool_call in ai_msg.tool_calls:
    tool_name = tool_call['name']
    tool_args = tool_call['args']
    
    selected_tool = {"search": search, "calculator": calculator}[tool_name]
    result = selected_tool.invoke(tool_args)
    
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call['id']))

# 生成最终回答
final_msg = llm_with_tools.invoke(messages)
print(final_msg.content)
```

---

## 附录：面试题频率统计

| 频率 | 题目数量 | 主题分布 |
|------|---------|----------|
| ⭐⭐⭐ 高频 | 10 题 | RAG、Memory、Tool、基础概念 |
| ⭐⭐ 中频 | 8 题 | Prompt、向量库、Agent |
| ⭐ 低频 | 8 题 | 优化、监控、高级特性 |

---

## 参考来源

- [LangChain 官方文档](https://python.langchain.com/)
- [RAGAS 评估框架](https://docs.ragas.io/)
- [Milvus 向量数据库文档](https://milvus.io/docs)
- 网络面试题汇总 (2025-2026)

---

*文档生成时间：2026 年*  
*基于项目代码 + 网络面试题整理*
