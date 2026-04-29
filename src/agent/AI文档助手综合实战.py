# 基于LangChain+Milvus向量数据库+通义千问模型的完整RAG（检索增强生成）系统
from typing import List

from dashscope import TextEmbedding
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_text_splitters import CharacterTextSplitter
from pydantic import ConfigDict, Field
from pymilvus import MilvusClient, DataType

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

#定义milvus数据库的collection名称
COLLECTION_NAME = "doc_qa_db"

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

# 初始化网页加载器
loader = WebBaseLoader(
    # 待加载的网页URL列表（Milvus概述、发布说明、快速开始）
    ["https://milvus.io/docs/zh/overview.md",
     "https://milvus.io/docs/zh/release_notes_md",
     "https://milvus.io/docs/zh/quickstart.md"],
    # 请求头配置：强制要求返回中文内容，避免加载到英文文档
    requests_kwargs={"headers": {"Accept-Language": "zh-CN"}}
)
# 执行加载，将网页内容转换为langchain的document对象（包含文本内容和元数据）
data = loader.load()

# 文本分割
#初始化文本分割器，解决长文本向量化效果差的问题
text_splitter_cn = CharacterTextSplitter(
    chunk_size=1024,    #每个文本片段的最大字符数，适配嵌入模型的输入限制
    chunk_overlap=20    #片段间重叠字符数，避免分隔导致上下文断裂
)

# 将加载的网页文档切分为多个小文本片段，提升后续检索的精准度
all_split = text_splitter_cn.split_documents(data)

# 初始化嵌入模型
# DashScopeEmbeddings 是 LangChain 对通义千问嵌入 API 的封装
# model="text-embedding-v4": 使用第四代通用文本嵌入模型（1024 维输出）
# max_retries=3: 请求失败时最多重试 3 次
# dashscope_api_key: 阿里云 API 密钥
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    max_retries=3,
    dashscope_api_key=ALIBABA_API_KEY
)

# 初始化milvus客户端
# MilvusClient 是 pymilvus 提供的高级客户端 API
# uri: Milvus 服务地址，本地部署使用 http://localhost:19530
# user/password: 数据库认证信息（如果启用了鉴权）
milvus_client = MilvusClient(
    uri="http://localhost:19530",      # Milvus 服务地址（本地部署）
    user="db_c3569fdc48b38a3",         # 数据库用户名
    password="Cm4~r1FM]f0z+sT;"        # 数据库密码
)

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
    collection_name=COLLECTION_NAME,  # 集合名称
    schema=schema,                     # 集合的 Schema 定义
)

# # 提取所有文档的文本内容
# texts = [doc.page_content for doc in all_split]

# 批量调用嵌入 API 生成向量
# TextEmbedding.call 是通义千问的原始 API 调用方式
# input 接受文本列表，一次调用可生成多个向量
# embedding_call = TextEmbedding.call(
#     model="text-embedding-v4",
#     input=texts
# )

# # 检查 API 调用是否成功
# if embedding_call.status_code != 200:
#     print(f"API 调用失败：code={embedding_call.code}, message={embedding_call.message}")
#     raise Exception(f"Embedding 失败：{embedding_call.code} - {embedding_call.message}")
#
# # 检查 output 是否为 None
# if embedding_call.output is None:
#     print(f"API 返回为空，完整响应：{embedding_call}")
#     raise Exception("API 返回为空响应")


# 从 API 响应中提取向量数据
# 响应结构：{"output": {"embeddings": [{"embedding": [...], "text_index": 0}, ...]}}
# embedding_list = [item["embedding"] for item in embedding_call.output["embeddings"]]

# 提取所有文档的文本内容
texts = [doc.page_content for doc in all_split]

# 分批生成向量（每批最多 10 个文本）
embedding_list = []
BATCH_SIZE = 10

for i in range(0, len(texts), BATCH_SIZE):
    batch_texts = texts[i:i + BATCH_SIZE]
    print(f"处理批次 {i // BATCH_SIZE + 1}: {len(batch_texts)} 个文本")

    embedding_call = TextEmbedding.call(
        model="text-embedding-v4",
        input=batch_texts
    )

    # 检查 API 调用是否成功
    if embedding_call.status_code != 200:
        raise Exception(f"Embedding 失败：{embedding_call.code} - {embedding_call.message}")

    # 从当前批次提取向量
    batch_embeddings = [item["embedding"] for item in embedding_call.output["embeddings"]]
    embedding_list.extend(batch_embeddings)

print(f"总共生成 {len(embedding_list)} 个向量")

# ----------------------------------------
# 步骤 9: 构造 Milvus 插入所需的数据格式
# ----------------------------------------
# MilvusClient.insert() 要求数据格式为字典列表
# 每个字典代表一行记录，必须包含所有必填字段
data = []

# 遍历文档和对应的向量，一一配对
# enumerate(zip(documents, embedding_list)) 生成：(索引，(文档，向量)) 的迭代器
for i, (doc, embedding) in enumerate(zip(all_split, embedding_list)):
    data.append({
        "id": i + 1,                # 主键 ID，从 1 开始递增
        "vector": embedding,         # 文档的向量表示（1024 维浮点列表）
        "text": doc.page_content,    # 文档原文（动态字段）
        "source": doc.metadata.get("source", "")  # 文档来源（动态字段）
    })

# insert 方法返回插入结果，包含插入数量和 ID 列表
result = milvus_client.insert(
    collection_name=COLLECTION_NAME,
    data=data
)

# 3. 创建索引（可选但推荐）
index_params = milvus_client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    metric_type="COSINE",
    index_type="IVF_FLAT",
    params={"nlist": 64}
)
milvus_client.create_index(COLLECTION_NAME, index_params)

# 4. 加载集合到内存 ← 必须添加这步
milvus_client.load_collection(COLLECTION_NAME)

# 定义用户查询问题：获取Milvus的Docker安装命令
query = "windows如何安装milvus，只告诉我命令就可以了"

# 1. 生成查询向量
query_vector_call = TextEmbedding.call(
    model="text-embedding-v4",
    input=[query]  # 注意：必须是列表
)
query_vector = query_vector_call.output["embeddings"][0]["embedding"]

# 测试基础相似性检索
# search = milvus_client.search(
#     collection_name=COLLECTION_NAME,  # 集合名称
#     data=[query_vector],               # 查询向量（二维列表）
#     limit=3,                           # 返回 3 个结果
#     output_fields=["text", "source"]   # 返回额外字段
# )
# print(search)

# 初始化llm
model = ChatOpenAI(
model="qwen3.5-plus",
    base_url=ALIBABA_BASE_URL,
    api_key=ALIBABA_API_KEY,
    temperature=0.7
)

#==========================构建RAG链式问答系统========================
# 创建检索器实例
# ============================================
# MilvusClientRetriever 是我们自定义的检索器类
# 它将 Milvus 的底层操作封装成 LangChain 标准接口
retriever = MilvusClientRetriever(
    milvus_client=milvus_client,      # Milvus 客户端
    collection_name=COLLECTION_NAME,  # 集合名称
    embedding_function=embeddings,    # 嵌入函数
    search_kwargs={"k": 3}            # 搜索参数：返回 3 个最相关的文档
)

# 定义提示词模板（Prompt Template），规范LLM的回答逻辑和格式
prompt_template = """
        你是一个AI文档助手，使用如下上下文来回答最后的问题
        如果你不知道答案，就说你不知道，不要试图编造答案。
        最多使用10句话，并尽可能简洁的回答。总是在答案末尾说"谢谢你的提问!"
        {content}  # 占位符：填充检索到的相关文档内容
        问题:{question}  # 占位符：填充用户的查询问题
"""

# 将字符串模板转换为LangChain的PromptTemplate对象，便于后续链式调用
rag_prompt = PromptTemplate.from_template(
    template=prompt_template
)

# 构建完整的RAG链式流程：
# 1. {"content": retriever, "question": RunnablePassthrough()}：并行执行，retriever检索相关内容，RunnablePassthrough透传用户问题
# 2. | rag_prompt：将检索内容和问题填充到提示词模板中
# 3. | model：将填充后的提示词输入给LLM，生成最终回答

rag_chain = ({"content": retriever, "question": RunnablePassthrough()} | rag_prompt | model)

results = rag_chain.invoke(query)
print(results)