# 检索器 retriever 实战
# ============================================
# 功能说明：
# 1. 定义自定义 MilvusClientRetriever 类，继承自 LangChain 的 BaseRetriever
# 2. 支持三种搜索模式：相似度搜索、阈值过滤搜索、MMR 多样性搜索
# 3. 演示如何将检索器与 LangChain RAG 链集成
# ============================================

# 导入通义千问文本嵌入 API
from dashscope import TextEmbedding
from langchain_classic.retrievers import MultiQueryRetriever

# 导入 LangChain 社区版的 DashScope 嵌入模型封装
from langchain_community.embeddings import DashScopeEmbeddings

# 导入 LangChain 文档数据模型
from langchain_core.documents import Document

# 导入 LangChain 检索器基类（所有自定义检索器都需继承此类）
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI

# 导入 Milvus 向量数据库客户端和字段类型
from pymilvus import MilvusClient, DataType

# 导入类型注解
from typing import List, Optional, Any

# 导入 Pydantic 配置和字段定义
from pydantic import Field, ConfigDict

# 从项目工具模块导入阿里云 API 密钥
from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL


# ============================================
# 自定义 MilvusClient 检索器类
# ============================================
class MilvusClientRetriever(BaseRetriever):
    """
    基于 MilvusClient 的自定义检索器

    继承自 LangChain 的 BaseRetriever 基类，提供以下功能：

    支持的搜索模式：
    - similarity: 相似度搜索（默认）- 返回最相似的文档
    - similarity_score_threshold: 带相似度阈值的搜索 - 只返回超过阈值的文档
    - mmr: 最大边际相关性搜索（MMR）- 在相关性和多样性之间平衡

    使用示例：
    ```python
    retriever = MilvusClientRetriever(
        milvus_client=client,
        collection_name="my_docs",
        embedding_function=embeddings,
        search_kwargs={"k": 5}
    )
    results = retriever.invoke("查询文本")
    ```
    """

    # Pydantic 配置：允许字段使用任意类型（默认只支持 JSON 可序列化的类型）
    # MilvusClient 不是 JSON 可序列化的，所以需要此配置
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ========================================
    # 类属性定义（检索器的配置参数）
    # ========================================

    # Milvus 客户端实例 - 用于执行向量搜索操作
    milvus_client: MilvusClient

    # 集合名称 - Milvus 中存储数据的 collection 名称
    collection_name: str

    # 嵌入函数 - 用于将文本查询转换为向量
    embedding_function: DashScopeEmbeddings

    # 搜索类型 - 决定使用哪种搜索算法
    # 可选值：'similarity', 'similarity_score_threshold', 'mmr'
    search_type: str = "similarity"

    # 搜索参数字典 - 存储搜索时的各种配置参数
    # 常用参数：k（返回数量）、score_threshold（相似度阈值）、fetch_k（MMR 候选数）、lambda_mult（MMR 多样性参数）
    search_kwargs: dict = Field(default_factory=dict)

    # ========================================
    # 核心方法：获取相关文档
    # ========================================
    def _get_relevant_documents(self, query: str) -> List[Document]:
        """
        获取与查询文本相关的文档（必须实现的抽象方法）

        这是检索器的核心方法，当调用 retriever.invoke(query) 时会被执行。
        LangChain 的 BaseRetriever 基类要求所有子类必须实现此方法。

        Args:
            query (str): 用户输入的查询文本，例如 "今天天气怎么样"

        Returns:
            List[Document]: 相关文档列表，每个 Document 包含 page_content（内容）和 metadata（元数据）

        工作流程：
        1. 将查询文本转换为向量
        2. 在 Milvus 中搜索相似向量
        3. 将搜索结果转换为 Document 格式
        4. 根据搜索类型进行后处理（如阈值过滤、MMR 多样性）
        """
        # ----------------------------------------
        # 步骤 1: 从 search_kwargs 中提取搜索参数
        # ----------------------------------------
        k = self.search_kwargs.get("k", 4)  # 返回文档数量，默认 4 个
        score_threshold = self.search_kwargs.get("score_threshold", 0.0)  # 相似度阈值，默认无限制
        fetch_k = self.search_kwargs.get("fetch_k", 20)  # MMR 算法的候选文档数，默认 20 个
        lambda_mult = self.search_kwargs.get("lambda_mult", 0.5)  # MMR 多样性参数，0=最多样，1=最相关

        # ----------------------------------------
        # 步骤 2: 生成查询向量
        # ----------------------------------------
        # 使用嵌入模型将文本查询转换为向量（与存入 Milvus 的向量使用相同模型）
        # embed_query 是单个文本的嵌入方法，返回一个 float 列表
        query_vector = self.embedding_function.embed_query(query)

        # ----------------------------------------
        # 步骤 3: 在 Milvus 中执行向量搜索
        # ----------------------------------------
        # search 方法返回嵌套列表：外层是每个查询的结果，内层是每个结果的详细信息
        # limit 参数：MMR 模式需要获取更多候选文档（fetch_k），其他模式只需 k 个
        results = self.milvus_client.search(
            collection_name=self.collection_name,      # 搜索的集合名称
            data=[query_vector],                        # 查询向量列表（支持批量查询）
            limit=fetch_k if self.search_type == "mmr" else k,  # 返回结果数量
            search_params={"nprobe": 10},              # 搜索参数：nprobe=探测的聚类数量
            output_fields=["text", "source"]            # 额外返回的字段（除了 id 和 distance）
        )

        # ----------------------------------------
        # 步骤 4: 将搜索结果转换为 Document 格式
        # ----------------------------------------
        # Milvus 返回的是字典格式，需要转换为 LangChain 的 Document 格式
        docs = []
        for hit in results[0]:  # results[0] 表示第一个查询向量的结果
            score = hit["distance"]  # 相似度分数（COSINE 模式下，值越大越相似）

            # 如果启用了阈值过滤且分数低于阈值，跳过此文档
            if self.search_type == "similarity_score_threshold" and score < score_threshold:
                continue

            # 创建 Document 对象
            docs.append(Document(
                page_content=hit["entity"]["text"],     # 文档正文内容
                metadata={
                    "source": hit["entity"]["source"],  # 文档来源（如 tweet、news）
                    "score": score                       # 相似度分数
                }
            ))

        # ----------------------------------------
        # 步骤 5: MMR 多样性处理（如果启用）
        # ----------------------------------------
        # MMR（Maximal Marginal Relevance）在相关性和多样性之间取得平衡
        # 避免返回大量内容相似的结果
        if self.search_type == "mmr":
            docs = self._maximal_marginal_relevance(docs, query_vector, k, lambda_mult)

        # ----------------------------------------
        # 步骤 6: 返回最终结果（限制为 k 个）
        # ----------------------------------------
        return docs[:k]

    # ========================================
    # 辅助方法：MMR 多样性搜索
    # ========================================
    def _maximal_marginal_relevance(
        self,
        docs: List[Document],
        query_vector: List[float],
        k: int,
        lambda_mult: float
    ) -> List[Document]:
        """
        最大边际相关性（MMR）搜索 - 增加结果多样性

        MMR 算法的核心思想：
        - 不仅考虑文档与查询的相关性
        - 还考虑文档与已选文档的差异性
        - 避免返回大量内容重复的结果

        参数说明：
        - lambda_mult = 1: 只考虑相关性（退化为普通相似度搜索）
        - lambda_mult = 0: 只考虑多样性（完全不关心相关性）
        - lambda_mult = 0.5: 平衡相关性和多样性（默认值）

        Args:
            docs (List[Document]): 候选文档列表（已通过相似度搜索获取）
            query_vector (List[float]): 查询向量
            k (int): 最终返回的文档数量
            lambda_mult (float): 多样性参数，范围 [0, 1]

        Returns:
            List[Document]: 经过多样性处理后的文档列表

        注意：
        这里是简化实现，完整版需要计算：
        1. 每个文档与查询的相似度
        2. 每个文档与已选文档的最大相似度
        3. MMR 分数 = lambda * 相似度 - (1-lambda) * 最大相似度
        """
        # 简化实现：基于内容去重
        # 完整的 MMR 实现需要使用 langchain_core.vectorstores.utils.maximal_marginal_relevance

        seen_contents = set()  # 记录已见过的文档内容
        unique_docs = []       # 存储去重后的文档

        for doc in docs:
            # 使用 page_content 的 hash 值作为去重依据
            # 如果两个文档内容相同，它们的 hash 值也相同
            content_hash = hash(doc.page_content)

            # 如果是新内容，加入结果列表
            if content_hash not in seen_contents:
                seen_contents.add(content_hash)
                unique_docs.append(doc)

                # 达到目标数量后停止
                if len(unique_docs) >= k:
                    break

        return unique_docs


# ============================================
# 主流程：初始化 Milvus 和嵌入模型
# ============================================

# ----------------------------------------
# 步骤 1: 初始化嵌入模型
# ----------------------------------------
# DashScopeEmbeddings 是 LangChain 对通义千问嵌入 API 的封装
# model="text-embedding-v4": 使用第四代通用文本嵌入模型（1024 维输出）
# max_retries=3: 请求失败时最多重试 3 次
# dashscope_api_key: 阿里云 API 密钥
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    max_retries=3,
    dashscope_api_key=ALIBABA_API_KEY
)

# ----------------------------------------
# 步骤 2: 初始化 Milvus 客户端
# ----------------------------------------
# MilvusClient 是 pymilvus 提供的高级客户端 API
# uri: Milvus 服务地址，本地部署使用 http://localhost:19530
# user/password: 数据库认证信息（如果启用了鉴权）
milvus_client = MilvusClient(
    uri="http://localhost:19530",      # Milvus 服务地址（本地部署）
    user="db_c3569fdc48b38a3",         # 数据库用户名
    password="Cm4~r1FM]f0z+sT;"        # 数据库密码
)

# ----------------------------------------
# 步骤 3: 定义集合名称
# ----------------------------------------
# collection 是 Milvus 中存储数据的基本单位，类似关系数据库的表
collection_name = "retriever_test"

# ----------------------------------------
# 步骤 4: 定义 Schema（数据结构）
# ----------------------------------------
# Schema 定义了集合中数据的结构，包括字段名称、类型、约束等
# auto_id=False: 关闭自动生成 ID，使用手动指定的 ID
# enable_dynamic_field=True: 允许插入 Schema 未定义的字段（类似 MongoDB 的动态字段）
schema = milvus_client.create_schema(
    auto_id=False,
    enable_dynamic_field=True
)

# ----------------------------------------
# 步骤 5: 添加字段定义
# ----------------------------------------
# 添加主键字段：id
# DataType.INT64: 64 位整数类型
# is_primary=True: 设为主键（类似数据库的 PRIMARY KEY）
schema.add_field("id", DataType.INT64, is_primary=True)

# 添加向量字段：vector
# DataType.FLOAT_VECTOR: 浮点向量类型
# dim=1024: 向量维度，必须与嵌入模型的输出维度一致
# text-embedding-v4 输出 1024 维，所以这里设为 1024
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)

# ----------------------------------------
# 步骤 6: 创建集合（Collection）
# ----------------------------------------
# 在 Milvus 中创建一个新的数据表
# 如果集合已存在，此操作会失败（需要先删除或检查存在性）
milvus_client.create_collection(
    collection_name=collection_name,  # 集合名称
    schema=schema                     # 集合的 Schema 定义
)

# ----------------------------------------
# 步骤 7: 准备测试文档
# ----------------------------------------
# Document 是 LangChain 的标准文档格式
# page_content: 文档正文内容
# metadata: 文档元数据（键值对，可用于过滤和返回附加信息）
document_1 = Document(
    page_content="I had chocalate chip pancakes and scrambled eggs for breakfast this morning.",
    metadata={"source": "tweet"}  # 标记文档来源为推特
)

document_2 = Document(
    page_content="The weather forecast for tomorrow is cloudy and overcast, with a high of 62 degrees.",
    metadata={"source": "news"}  # 标记文档来源为新闻
)

document_3 = Document(
    page_content="Building an exciting new project with LangChain - come check it out!",
    metadata={"source": "tweet"}
)

document_4 = Document(
    page_content="Robbers broke into the city bank and stole $1 million in cash.",
    metadata={"source": "news"}
)

document_5 = Document(
    page_content="Wow! That was an amazing movie. I can't wait to see it again.",
    metadata={"source": "tweet"}
)

# 将所有 Document 对象整合为列表，方便批量处理
documents = [
    document_1,
    document_2,
    document_3,
    document_4,
    document_5
]

# # ----------------------------------------
# # 步骤 8: 生成向量并插入数据
# # ----------------------------------------
# # 提取所有文档的文本内容
# texts = [doc.page_content for doc in documents]
#
# # 批量调用嵌入 API 生成向量
# # TextEmbedding.call 是通义千问的原始 API 调用方式
# # input 接受文本列表，一次调用可生成多个向量
# embedding_call = TextEmbedding.call(
#     model="text-embedding-v4",
#     input=texts
# )
#
# # 从 API 响应中提取向量数据
# # 响应结构：{"output": {"embeddings": [{"embedding": [...], "text_index": 0}, ...]}}
# embedding_list = [item["embedding"] for item in embedding_call.output["embeddings"]]
#
# # ----------------------------------------
# # 步骤 9: 构造 Milvus 插入所需的数据格式
# # ----------------------------------------
# # MilvusClient.insert() 要求数据格式为字典列表
# # 每个字典代表一行记录，必须包含所有必填字段
# data = []
#
# # 遍历文档和对应的向量，一一配对
# # enumerate(zip(documents, embedding_list)) 生成：(索引，(文档，向量)) 的迭代器
# for i, (doc, embedding) in enumerate(zip(documents, embedding_list)):
#     data.append({
#         "id": i + 1,                # 主键 ID，从 1 开始递增
#         "vector": embedding,         # 文档的向量表示（1024 维浮点列表）
#         "text": doc.page_content,    # 文档原文（动态字段）
#         "source": doc.metadata.get("source", "")  # 文档来源（动态字段）
#     })
#
# # ----------------------------------------
# # 步骤 10: 插入数据到 Milvus
# # ----------------------------------------
# # insert 方法返回插入结果，包含插入数量和 ID 列表
# result = milvus_client.insert(
#     collection_name=collection_name,
#     data=data
# )
#
# # 打印插入结果
# print(f"插入成功：{result}")
#
# # ----------------------------------------
# # 步骤 11: 创建向量索引
# # ----------------------------------------
# # 索引是加速向量搜索的关键
# # 没有索引的搜索需要遍历所有向量（暴力搜索），时间复杂度 O(n)
# # 有索引的搜索可以将时间复杂度降低到 O(log n)
#
# # 准备索引参数
# index_params = milvus_client.prepare_index_params()
#
# # 添加索引配置
# index_params.add_index(
#     field_name="vector",         # 索引作用在 vector 字段上
#     metric_type="COSINE",        # 距离度量类型：余弦相似度
#     index_type="IVF_FLAT",       # 索引类型：倒排文件索引 + 平铺
#     params={"nlist": 64}         # IVF 参数：将向量空间分为 64 个簇（聚类）
# )
#
# # 创建索引（异步操作，可能在后台构建）
# milvus_client.create_index(collection_name, index_params)
#
# # ----------------------------------------
# # 步骤 12: 加载集合到内存
# # ----------------------------------------
# # Milvus 需要先将集合加载到内存才能进行搜索
# # 加载过程会将索引和数据载入内存，提高搜索速度
# milvus_client.load_collection(collection_name)
#
# ============================================
# 创建检索器实例
# ============================================
# MilvusClientRetriever 是我们自定义的检索器类
# 它将 Milvus 的底层操作封装成 LangChain 标准接口
retriever = MilvusClientRetriever(
    milvus_client=milvus_client,      # Milvus 客户端
    collection_name=collection_name,  # 集合名称
    embedding_function=embeddings,    # 嵌入函数
    search_kwargs={"k": 3}            # 搜索参数：返回 3 个最相关的文档
)

# 初始化大语言模型
model=ChatOpenAI(
    model="qwen3.5-plus",
    base_url=ALIBABA_BASE_URL,
    api_key=ALIBABA_API_KEY,
    temperature=0.7
)

# ============================================
# 测试检索器功能
# ============================================

#初始化多查询检索器,通过llm生成多个语义相近的query，分别检索后融合结果
retriever_from_llm = MultiQueryRetriever.from_llm(
    llm=model,
    retriever=retriever,
)
print(retriever_from_llm)

results = retriever_from_llm.invoke("What did I eat for breakfast")
print(results)

# # ----------------------------------------
# # 测试 1: 基本相似度搜索
# # ----------------------------------------
# # 使用默认的 similarity 模式，返回最相似的 k 个文档
# print("\n===== 测试 1: 相似度搜索 (默认) =====")
# query = "What did I eat for breakfast?"  # 查询：我早餐吃了什么？
# results = retriever.invoke(query)  # 调用检索器
# print(f"查询：{query}")
# for i, doc in enumerate(results, 1):
#     # 打印结果：序号、相似度分数、内容摘要、来源
#     print(f"  {i}. [{doc.metadata['score']:.4f}] {doc.page_content[:60]}... (source: {doc.metadata['source']})")
#
# # ----------------------------------------
# # 测试 2: 带阈值的搜索
# # ----------------------------------------
# # 使用 similarity_score_threshold 模式，只返回相似度超过阈值的文档
# # 适用于对结果质量要求较高的场景
# print("\n===== 测试 2: 带阈值的搜索 =====")
# retriever_threshold = MilvusClientRetriever(
#     milvus_client=milvus_client,
#     collection_name=collection_name,
#     embedding_function=embeddings,
#     search_type="similarity_score_threshold",          # 启用阈值过滤
#     search_kwargs={"k": 3, "score_threshold": 0.5}     # 只返回相似度>0.5 的文档
# )
# query2 = "weather forecast"  # 查询：天气预报
# results2 = retriever_threshold.invoke(query2)
# print(f"查询：{query2}")
# for i, doc in enumerate(results2, 1):
#     print(f"  {i}. [{doc.metadata['score']:.4f}] {doc.page_content[:60]}... (source: {doc.metadata['source']})")
#
# # ----------------------------------------
# # 测试 3: MMR 多样性搜索
# # ----------------------------------------
# # 使用 mmr 模式，在相关性和多样性之间取得平衡
# # 适用于需要获取多元化信息的场景（避免返回大量相似内容）
# print("\n===== 测试 3: MMR 多样性搜索 =====")
# retriever_mmr = MilvusClientRetriever(
#     milvus_client=milvus_client,
#     collection_name=collection_name,
#     embedding_function=embeddings,
#     search_type="mmr",                                    # 启用 MMR
#     search_kwargs={"k": 3, "fetch_k": 5, "lambda_mult": 0.7}  # lambda_mult=0.7 偏向相关性但保留一定多样性
# )
# query3 = "tweet news"  # 查询：推文和新闻
# results3 = retriever_mmr.invoke(query3)
# print(f"查询：{query3}")
# for i, doc in enumerate(results3, 1):
#     print(f"  {i}. [{doc.metadata['score']:.4f}] {doc.page_content[:60]}... (source: {doc.metadata['source']})")
#
# # ----------------------------------------
# # 测试 4: 与 LangChain RAG 链集成
# # ----------------------------------------
# # 展示如何将检索器嵌入到 LangChain 的 RAG（检索增强生成）流程中
# # RAG 流程：用户问题 → 检索器 → 相关文档 → LLM → 最终答案
# print("\n===== 测试 4: 与 LangChain RAG 链集成 =====")
#
# # 导入 LangChain 的提示模板和输出解析器
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
#
# # 定义文档格式化函数
# # 将 Document 列表转换为字符串，供 LLM 阅读
# def format_docs(docs):
#     """将文档列表格式化为字符串，用双换行符分隔"""
#     return "\n\n".join(doc.page_content for doc in docs)
#
# # 创建 RAG 提示模板
# # 模板包含两个变量：{context}（检索到的文档）和 {question}（用户问题）
# prompt = ChatPromptTemplate.from_template(
#     """基于以下上下文回答问题：
#
# 上下文：
# {context}
#
# 问题：{question}
# 回答："""
# )
#
# # 打印使用说明
# # 完整的 RAG 链需要使用 LangChain 的表达式语言 (LCEL):
# # chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
# print("RAG 链已配置，可以使用 retriever | format_docs | prompt | llm 进行问答")
# print("""
# 完整示例（需要配置 LLM）:
#     from langchain_openai import ChatOpenAI
#     from langchain_core.runnables import RunnablePassthrough
#
#     llm = ChatOpenAI(model="gpt-4")
#
#     rag_chain = (
#         {"context": retriever | format_docs, "question": RunnablePassthrough()}
#         | prompt
#         | llm
#         | StrOutputParser()
#     )
#
#     response = rag_chain.invoke("我早餐吃了什么？")
# """)
