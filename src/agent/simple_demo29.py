# Milvus 向量数据库操作示例 - 直接使用 MilvusClient API
# 说明：由于 langchain_milvus 存在新旧 API 兼容性问题，直接使用 MilvusClient API

# 导入文档数据模型（用于定义文档结构和元数据）
from langchain_core.documents import Document

# 导入 Milvus 客户端类和字段数据类型
from pymilvus import MilvusClient, DataType

# 导入阿里云 API 密钥（从项目工具模块获取）
from agent.env_utils import ALIBABA_API_KEY

# 导入 DashScope 通义千问 SDK 主模块
import dashscope

# 导入通义千问文本嵌入（文本向量化）功能
from dashscope import TextEmbedding


# ============================================
# 1. 初始化通义千问嵌入模型
# ============================================
# 设置 DashScope API 密钥，用于调用通义千问服务
dashscope.api_key = ALIBABA_API_KEY


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    使用通义千问 text-embedding-v4 模型生成文本向量。

    Args:
        texts: 文本字符串列表

    Returns:
        二维浮点数列表，每个子列表是一个文本的 1024 维向量表示
    """
    # 调用通义千问 API 生成向量
    response = TextEmbedding.call(
        model="text-embedding-v4",  # 指定使用 text-embedding-v4 模型
        input=texts,                 # 输入要嵌入的文本列表
    )

    # 检查 API 调用是否成功（HTTP 状态码 200 表示成功）
    if response.status_code == 200:
        # 从响应中提取向量数据，每个 item 包含一个 embedding 字段
        return [item["embedding"] for item in response.output["embeddings"]]
    else:
        # API 调用失败，抛出异常并显示错误码和错误信息
        raise Exception(f"Embedding 失败：{response.code} - {response.message}")


# ============================================
# 2. 初始化 Milvus 客户端
# ============================================
# 创建 Milvus 客户端实例，用于连接和操作 Milvus 向量数据库
milvus_client = MilvusClient(
    uri="http://localhost:19530",          # Milvus 服务地址（本地部署）
    user="db_c3569fdc48b38a3",             # 数据库用户名
    password="Cm4~r1FM]f0z+sT;",            #
)

# 定义集合名称（Milvus 中的集合类似关系数据库的表）
collection_name = "langchain_collection"

# 检查集合是否已存在，如果存在则删除（用于演示，生产环境请谨慎使用）
if milvus_client.has_collection(collection_name):
    milvus_client.drop_collection(collection_name)

# 创建集合的 schema（定义数据结构）
schema = milvus_client.create_schema(
    auto_id=False,              # 关闭自动 ID 生成，手动指定主键 ID
    enable_dynamic_field=True,  # 启用动态字段，允许插入 schema 未定义的字段
)

# 添加主键字段：id，类型为 64 位整数，设为主键
schema.add_field("id", DataType.INT64, is_primary=True)

# 添加向量字段：vector，类型为浮点向量，维度为 1024（与 text-embedding-v4 输出维度一致）
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)

# 创建集合（在 Milvus 中创建一个新的数据表）
milvus_client.create_collection(
    collection_name=collection_name,  # 集合名称
    schema=schema,                    # 集合的 schema 定义
)

# 准备索引参数（用于加速向量相似度搜索）
index_params = milvus_client.prepare_index_params()

# 添加索引配置
index_params.add_index(
    field_name="vector",         # 索引作用在 vector 字段上
    metric_type="COSINE",        # 使用余弦相似度计算向量距离
    index_type="IVF_FLAT",       # 使用 IVF-Flat 索引类型（适合中等规模数据）
    params={"nlist": 60}       # IVF 聚类参数，将向量空间分为 60 个簇
)

# 创建索引（异步操作，可能需要在后台构建）
milvus_client.create_index(collection_name, index_params)

# 加载集合到内存（Milvus 需要先将集合加载到内存才能进行搜索）
milvus_client.load_collection(collection_name)


# ============================================
# 3. 准备文档数据
# ============================================
# 定义 10 个测试文档，包含文本内容和元数据
documents = [
    Document(
        page_content="I had chocalate chip pancakes and scrambled eggs for breakfast this morning.",  # 文档正文
        metadata={"source": "tweet"},  # 元数据：文档来源是推文
    ),
    Document(
        page_content="The weather forecast for tomorrow is cloudy and overcast, with a high of 62 degrees.",
        metadata={"source": "news"},   # 元数据：文档来源是新闻
    ),
    Document(
        page_content="Building an exciting new project with LangChain - come check it out!",
        metadata={"source": "tweet"},  # 元数据：文档来源是推文
    ),
    Document(
        page_content="Robbers broke into the city bank and stole $1 million in cash.",
        metadata={"source": "news"},   # 元数据：文档来源是新闻
    ),
    Document(
        page_content="Wow! That was an amazing movie. I can't wait to see it again.",
        metadata={"source": "tweet"},  # 元数据：文档来源是推文
    ),
    Document(
        page_content="Is the new iPhone worth the price? Read this review to find out.",
        metadata={"source": "website"},# 元数据：文档来源是网站
    ),
    Document(
        page_content="The top 10 soccer players in the world right now.",
        metadata={"source": "website"},# 元数据：文档来源是网站
    ),
    Document(
        page_content="LangGraph is the best framework for building stateful, agentic applications!",
        metadata={"source": "tweet"},  # 元数据：文档来源是推文
    ),
    Document(
        page_content="The stock market is down 500 points today due to fears of a recession.",
        metadata={"source": "news"},   # 元数据：文档来源是新闻
    ),
    Document(
        page_content="I have a bad feeling I am going to get deleted :(",
        metadata={"source": "tweet"},  # 元数据：文档来源是推文
    ),
]


# ============================================
# 4. 生成向量并插入数据
# ============================================
# 初始化 ID 列表，用于记录成功插入的文档 ID
ids = []

# 遍历所有文档，逐个处理
for i, doc in enumerate(documents):
    # 调用嵌入 API 生成当前文档的向量表示
    # get_embeddings 返回二维列表，取 [0] 获取第一个向量
    embedding = get_embeddings([doc.page_content])
    vector = embedding[0]

    # 准备要插入的数据字典，包含所有字段
    data = {
        "id": i + 1,                # 主键 ID，从 1 开始递增
        "vector": vector,           # 文档的向量表示
        "text": doc.page_content,   # 文档原文（动态字段）
        "source": doc.metadata.get("source", ""),  # 文档来源（动态字段）
    }

    # 将单条数据插入到 Milvus 集合中
    milvus_client.insert(collection_name, data)

    # 将 ID 添加到结果列表
    ids.append(i + 1)

# 打印插入结果，显示所有成功插入的文档 ID
print(f"插入成功，IDs: {ids}")


# ============================================
# 5. 测试向量搜索
# ============================================
# 生成查询向量：将查询文本"breakfast food"转换为向量
query_embeddings = get_embeddings(["breakfast food"])

# 取第一个（也是唯一一个）查询向量
query_vector = query_embeddings[0]

# 打印查询向量的基本信息，用于调试
print(f"查询向量维度：{len(query_vector)}, 类型：{type(query_vector[0])}")

# 将向量元素转换为 Python 原生 float 类型（确保兼容性）
query_vector = [float(x) for x in query_vector]

# 执行向量相似度搜索
results = milvus_client.search(
    collection_name=collection_name,      # 要搜索的集合名称
    data=[query_vector],                  # 查询向量（二维列表格式）
    limit=3,                              # 返回最相似的 3 个结果
    search_params={"nprobe": 10},         # 搜索参数：探测 10 个 IVF 簇
    output_fields=["text", "source"],     # 返回结果中附加 text 和 source 字段
)

# 打印搜索结果
print("\n搜索结果:")
# 遍历搜索结果（results[0] 是因为批量查询返回多个查询的结果列表）
for hit in results[0]:
    # 打印每条结果：显示前 50 个字符的文本、来源和相似度分数
    print(f"  - {hit['entity']['text'][:50]}... (source: {hit['entity']['source']}, score: {hit['distance']:.4f})")
