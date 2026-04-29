# LangChain 核心知识点整理

> 基于项目中 `agent` 目录下的实战代码整理

---

## 目录

1. [LLM 调用与配置](#1-llm-调用与配置)
2. [Prompt 模板](#2-prompt-模板)
3. [Chain 链式调用](#3-chain-链式调用)
4. [Output Parser 输出解析器](#4-output-parser-输出解析器)
5. [Text Splitter 文本分割器](#5-text-splitter-文本分割器)
6. [Embeddings 嵌入模型](#6-embeddings-嵌入模型)
7. [Vector Store 向量数据库](#7-vector-store-向量数据库)
8. [Memory 记忆管理](#8-memory-记忆管理)
9. [Runnable 核心组件](#9-runnable-核心组件)
10. [Tool 工具系统](#10-tool-工具系统)
11. [Agent 智能体](#11-agent-智能体)

---

## 1. LLM 调用与配置

### 知识点

LangChain 支持多种大模型接入方式，核心是使用统一的接口封装不同厂商的 API。

### 示例代码

```python
from langchain_openai import ChatOpenAI
from langchain_qwq import ChatQwen

# 方式 1：使用 OpenAI 兼容 API（阿里云通义千问）
qw_llm = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,  # 兼容 OpenAI 格式的接口地址
    temperature=0.5  # 随机性参数，0-1 之间
)

# 方式 2：使用 ChatQwen（具备深度思考能力）
qw_llm2 = ChatQwen(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.5
)
```

### 通俗易懂原理

**LLM 是什么？** 大语言模型（Large Language Model），可以理解为"读过很多书的助手"，能理解你的问题并给出回答。

**temperature 参数：** 
- `0.0` = 完全理性，每次回答几乎一样
- `0.7` = 平衡模式，有一定创造性
- `1.0` = 完全放飞，创意十足但可能跑题

---

## 2. Prompt 模板

### 知识点

Prompt 模板是预先设计好的"问题框架"，运行时填入具体内容即可。

### 示例代码

```python
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

# 方式 1：ChatPromptTemplate（推荐，支持多角色）
prompt = ChatPromptTemplate.from_template(
    "用 100 个字解释或介绍这个{concept}"
)

# 方式 2：多角色消息模板
prompt_multi = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，{instruction}"),
    ("human", "{input}")
])

# 使用示例
formatted = prompt.invoke({"concept": "多线程"})
```

### 通俗易懂原理

**Prompt 模板 = 填空题模板**

比如：`"请介绍一下{xxx}"` 

- `{xxx}` 是占位符
- 运行时填入 `"人工智能"` → `"请介绍一下人工智能"`
- 填入 `"Python"` → `"请介绍一下 Python"`

---

## 3. Chain 链式调用

### 知识点

Chain 是 LangChain 的核心概念，使用 `|` 符号将多个组件串联起来，数据从左到右流动。

### 示例代码

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# 定义各组件
prompt = ChatPromptTemplate.from_template("用 100 字解释{concept}")
llm = ChatOpenAI(model="qwen3.5-plus")
parser = StrOutputParser()

# 构建链：Prompt → LLM → Parser
chain = prompt | llm | parser

# 调用链
response = chain.invoke({"concept": "机器学习"})
print(response)  # 直接输出字符串结果

# 流式调用（实时显示输出）
for chunk in chain.stream({"concept": "深度学习"}):
    print(chunk, end="", flush=True)
```

### 通俗易懂原理

**Chain = 流水线工厂**

```
原材料 (用户输入) → 加工站 1(Prompt 格式化) → 加工站 2(LLM 生成) → 加工站 3(解析输出) → 成品 (最终答案)
```

每个 `|` 就像工厂里的传送带，把上一个环节的产出传给下一个环节。

---

## 4. Output Parser 输出解析器

### 知识点

Output Parser 将 LLM 的输出转换为指定格式（字符串、JSON、Pydantic 对象等）。

### 示例代码

#### 4.1 字符串解析器

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
# 将 Message 对象转为纯字符串
```

#### 4.2 Pydantic 结构化输出（推荐）

```python
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 1. 定义输出数据结构
class SentimentResult(BaseModel):
    sentiment: str  # 情感倾向（正面/负面/中性）
    confidence: float  # 置信度 0-1
    keyword: list[str]  # 关键词列表

# 2. 创建解析器
parser = PydanticOutputParser(pydantic_object=SentimentResult)

# 3. 构建提示词（注入格式指令）
prompt = ChatPromptTemplate.from_template(
    "请对这句话进行情感分析：{input}，遵守格式{format_instructions}"
).partial(format_instructions=parser.get_format_instructions())

# 4. 构建完整链
chain = prompt | llm | parser

# 5. 调用并获得结构化结果
result = chain.invoke({"input": "商品很好，物流也快！"})
print(result.sentiment)     # 正面
print(result.confidence)    # 0.95
print(result.keyword)       # ["商品", "物流"]
```

### 通俗易懂原理

**Output Parser = 翻译官**

- LLM 输出可能是各种格式（文本、JSON、XML...）
- Parser 负责"翻译"成你需要的格式
- Pydantic Parser 还能验证数据是否符合要求

---

## 5. Text Splitter 文本分割器

### 知识点

将长文本切分成小片段，用于向量数据库检索或 RAG 场景。

### 示例代码

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 初始化分割器
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # 每片最大 1000 字符
    chunk_overlap=100,      # 相邻片段重叠 100 字符（保持上下文连贯）
    separators=["\n\n", "\n", " ", ""]  # 分隔符优先级
)

# 执行分割
docs = splitter.split_documents(long_documents)

# 按编程语言特性分割代码
from langchain_text_splitters import Language
python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=200,
    chunk_overlap=50
)
```

### 通俗易懂原理

**Text Splitter = 切蛋糕的刀**

- `chunk_size` = 每块蛋糕的大小
- `chunk_overlap` = 相邻两块重叠的部分（确保奶油不会切断）
- `separators` = 优先沿着哪里切（先找空行→再找换行→再找空格）

**最佳实践：**
- `chunk_size`: 500-1000 字符
- `chunk_overlap`: chunk_size 的 10%-20%

---

## 6. Embeddings 嵌入模型

### 知识点

Embeddings 将文本转换为向量（数字列表），让计算机能"理解"文本含义。

### 示例代码

```python
from langchain_community.embeddings import DashScopeEmbeddings
from dashscope import TextEmbedding

# 方式 1：LangChain 封装
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=ALIBABA_API_KEY
)

# 方式 2：原生 API 调用
response = TextEmbedding.call(
    model="text-embedding-v4",
    input=["机器学习是什么", "深度学习是什么"]
)
vectors = [item["embedding"] for item in response.output["embeddings"]]
```

### 通俗易懂原理

**Embeddings = 文本的"指纹"**

- 相似含义的文本 → 指纹相近 → 向量距离近
- 不同含义的文本 → 指纹不同 → 向量距离远

比如：
- `"猫"` → `[0.1, 0.8, 0.3, ...]`
- `"狗"` → `[0.2, 0.7, 0.4, ...]` （相近，都是宠物）
- `"汽车"` → `[0.9, 0.1, 0.2, ...]` （较远，是交通工具）

---

## 7. Vector Store 向量数据库

### 知识点

向量数据库存储"文本指纹"，支持语义搜索（不是关键字匹配，而是含义匹配）。

### 示例代码

#### 7.1 Chroma（轻量级，适合开发）

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# 从文档创建向量库
vector_store = Chroma.from_documents(
    documents=split_docs,
    embedding=OpenAIEmbeddings()
)

# 相似度搜索
results = vector_store.similarity_search("机器学习", k=3)
```

#### 7.2 Milvus（生产级，适合大规模）

```python
from pymilvus import MilvusClient, DataType

# 1. 初始化客户端
milvus_client = MilvusClient(
    uri="http://localhost:19530",
    user="db_user",
    password="password"
)

# 2. 创建集合 schema
schema = milvus_client.create_schema(auto_id=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("text", DataType.VARCHAR, max_length=65535)

# 3. 创建集合
milvus_client.create_collection("doc_qa_db", schema=schema)

# 4. 创建索引（加速搜索）
index_params = milvus_client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    metric_type="COSINE",
    index_type="IVF_FLAT",
    params={"nlist": 60}
)
milvus_client.create_index("doc_qa_db", index_params)

# 5. 插入数据
data = [
    {"id": 1, "vector": vector1, "text": "文档内容 1"},
    {"id": 2, "vector": vector2, "text": "文档内容 2"}
]
milvus_client.insert("doc_qa_db", data)

# 6. 向量搜索
query_vector = generate_query_vector("机器学习")
results = milvus_client.search(
    collection_name="doc_qa_db",
    data=[query_vector],
    limit=3,
    output_fields=["text"]
)
```

### 通俗易懂原理

**向量数据库 = 图书馆索引系统**

传统搜索：找"苹果"→ 匹配含"苹果"的书
向量搜索：找"苹果"→ 找到"水果""iPhone""科技公司"相关的所有书

**搜索过程：**
1. 用户问题转为向量
2. 在数据库中找"距离最近"的向量
3. 返回对应的原始文本

---

## 8. Memory 记忆管理

### 知识点

Memory 让 AI 记住历史对话，实现上下文关联的多轮对话。

### 8.1 ConversationBufferMemory（原始记忆）

```python
from langchain_classic.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)
# 存储所有原始对话，适合短对话
```

### 8.2 ConversationSummaryMemory（摘要记忆，推荐）

```python
from langchain_classic.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(
    llm=model,
    return_messages=True,
    memory_key="chat_history"
)

# 保存对话（自动摘要）
memory.save_context({"input": "我叫老王"}, {"output": "你好老王"})
memory.save_context({"input": "我是大学生"}, {"output": "很高兴认识你"})

# 加载摘要
summary = memory.load_memory_variables({})["chat_history"]
```

### 8.3 RunnableWithMessageHistory（新式记忆）

```python
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# 1. 定义会话历史获取函数
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 2. 封装带记忆的链
chain_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# 3. 调用时传入 session_id
response = chain_with_history.invoke(
    {"input": "什么是 JVM"},
    config={"configurable": {"session_id": "user_123"}}
)
```

### 8.4 Redis 持久化记忆（生产环境）

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

def get_session_history(user_id: str, session_id: str):
    key = f"chat:{user_id}:{session_id}"
    return RedisChatMessageHistory(session_id=key, url="redis://localhost:6379")
```

### 通俗易懂原理

**Memory = 聊天记录本**

- `BufferMemory`: 把所有聊天记录抄下来（太长会占满本子）
- `SummaryMemory`: 每聊几句就总结一次（本子永远够用）
- `RunnableWithMessageHistory`: 给每个用户发独立的本子（多会话隔离）
- `Redis`: 把本子存到保险柜（程序重启也不丢）

---

## 9. Runnable 核心组件

### 知识点

Runnable 是 LangChain 的基石，所有组件都实现了 Runnable 接口。

### 9.1 RunnablePassthrough（透传）

```python
from langchain_core.runnables import RunnablePassthrough

# 原样传递输入
chain = RunnablePassthrough()
result = chain.invoke({"a": 1, "b": 2})  # {"a": 1, "b": 2}
```

### 9.2 RunnablePassthrough.assign（扩展字段）

```python
from langchain_core.runnables import RunnablePassthrough

# 在透传基础上添加新字段
chain = RunnablePassthrough().assign(
    chat_history=lambda x: memory.load_memory_variables({})["chat_history"]
)
# 输入：{"input": "问题"}
# 输出：{"input": "问题", "chat_history": "..."}
```

### 9.3 RunnableLambda（自定义函数）

```python
from langchain_core.runnables import RunnableLambda

# 将普通函数转为 Runnable
def my_func(x):
    return x * 2

chain = RunnableLambda(my_func)
```

### 9.4 RunnableBranch（条件分支）

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

# 定义分支条件
def is_math_question(x):
    return "计算" in x or "数学" in x

def is_chat_question(x):
    return "你好" in x or "聊天" in x

# 创建分支链
branch = RunnableBranch(
    (is_math_question, math_chain),    # 条件 1 成立 → 走数学链
    (is_chat_question, chat_chain),    # 条件 2 成立 → 走聊天链
    default_chain                        # 都不成立 → 走默认链
)
```

### 通俗易懂原理

**Runnable = 乐高积木**

每个组件都是一块积木，通过 `|` 拼接起来：
- `RunnablePassthrough` = 直通管（原样传递）
- `RunnableLambda` = 自定义加工器
- `RunnableBranch` = 三向阀门（根据条件分流）

---

## 10. Tool 工具系统

### 知识点

Tool 让 LLM 能够调用外部函数（计算器、搜索 API、数据库等）。

### 示例代码

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# 1. 定义工具
@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘法"""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的加法"""
    return a + b

# 2. 绑定工具到模型
model = ChatOpenAI(model="qwen3.5-plus")
llm_with_tools = model.bind_tools([multiply, add])

# 3. 调用（模型自动决定使用哪个工具）
query = "计算 25*48 等于多少？"
ai_message = llm_with_tools.invoke([HumanMessage(content=query)])

# 4. 执行工具
for tool_call in ai_message.tool_calls:
    selected_tool = {"add": add, "multiply": multiply}[tool_call['name'].lower()]
    result = selected_tool.invoke(tool_call)

# 5. 生成最终回答
final_response = llm_with_tools.invoke([HumanMessage(content=query), ai_message, result])
```

### 通俗易懂原理

**Tool = 给 AI 配备工具箱**

- AI 不会算数？→ 给个计算器工具
- AI 不知道天气？→ 给个天气 API 工具
- AI 查不到资料？→ 给个搜索工具

AI 的工作流程：
1. 理解问题
2. 判断需要用什么工具
3. 调用工具获取结果
4. 结合结果生成回答

---

## 11. Agent 智能体

### 知识点

Agent = LLM + Tools + Memory，能自主规划任务、调用工具、持续执行。

### 示例代码框架

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor

# 1. 定义工具
@tool
def search(query: str):
    """联网搜索"""
    pass

@tool
def calculator(expr: str):
    """计算数学表达式"""
    pass

# 2. 创建 Agent
model = ChatOpenAI()
tools = [search, calculator]
agent = create_tool_calling_agent(model, tools, prompt)

# 3. 执行
executor = AgentExecutor(agent=agent, tools=tools)
result = executor.invoke({"input": "今天北京的天气如何？"})
```

### 通俗易懂原理

**Agent = 私人助理**

- 你说："帮我查一下北京天气，如果下雨就提醒我带伞"
- 助理（Agent）的工作：
  1. 理解任务
  2. 查天气（调用搜索工具）
  3. 判断是否下雨
  4. 下雨→发提醒（调用通知工具）
  5. 回复你："已查好，今天有雨，记得带伞"

---

## 附录：快速参考表

| 组件 | 作用 | 一句话总结 |
|------|------|------------|
| LLM | 大模型调用 | 让 AI 思考生成内容 |
| Prompt | 提示词模板 | 教 AI 怎么回答 |
| Chain | 链式调用 | 流水线处理任务 |
| Parser | 输出解析 | 把 AI 输出转为指定格式 |
| Splitter | 文本分割 | 长文本切小片段 |
| Embedding | 文本向量化 | 文字转为数字指纹 |
| VectorStore | 向量数据库 | 语义搜索仓库 |
| Memory | 记忆管理 | 记住历史对话 |
| Runnable | 运行组件 | 可拼接的功能模块 |
| Tool | 工具 | AI 的外部能力 |
| Agent | 智能体 | 自主规划任务的 AI |

---

*文档生成时间：2026 年*
*基于项目代码整理*
