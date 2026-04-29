# Milvus 向量数据库操作示例 - 直接使用 MilvusClient API
# 说明：由于 langchain_milvus 存在新旧 API 兼容性问题，直接使用 MilvusClient API
from langchain_community.embeddings import DashScopeEmbeddings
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


embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",        # 指定嵌入模型版本：第二代通用文本嵌入模型（生成高质量向量）
    max_retries=3,                    # 请求失败时的重试次数：最多重试3次，提升稳定性
    dashscope_api_key=ALIBABA_API_KEY, # 通义千问API密钥（需替换为自己的有效密钥）
)


# ============================================
# 2. 初始化 Milvus 客户端
# ============================================
# 创建 Milvus 客户端实例，用于连接和操作 Milvus 向量数据库
milvus_client = MilvusClient(
    uri="http://localhost:19530",          # Milvus 服务地址（本地部署）
    user="db_c3569fdc48b38a3",             # 数据库用户名
    password="Cm4~r1FM]f0z+sT;"            # 数据库密码
)

# 定义集合名称（Milvus 中的集合类似关系数据库的表）
collection_name = "mmr_test"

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

# ============================================
# 3. 准备文档数据
# ============================================
# 定义 10 个测试文档，包含文本内容和元数据
document_1 = Document(
    page_content="I had chocalate chip pancakes and scrambled eggs for breakfast this morning.",
    metadata={"source": "tweet"},  # 元数据：文档来源为推特
)

document_2 = Document(
    page_content="The weather forecast for tomorrow is cloudy and overcast, with a high of 62 degrees.",
    metadata={"source": "news"},   # 元数据：文档来源为新闻
)

document_3 = Document(
    page_content="Building an exciting new project with LangChain - come check it out!",
    metadata={"source": "tweet"},
)

document_4 = Document(
    page_content="Robbers broke into the city bank and stole $1 million in cash.",
    metadata={"source": "news"},
)

document_5 = Document(
    page_content="Wow! That was an amazing movie. I can't wait to see it again.",
    metadata={"source": "tweet"},
)

# 将所有文档整合为列表，方便批量操作
documents = [
    document_1,
    document_2,
    document_3,
    document_4,
    document_5
]


# ============================================
# 4. 生成向量并插入数据
# ============================================
# 批量生成所有文档的向量
texts = [doc.page_content for doc in documents]
response = TextEmbedding.call(
    model="text-embedding-v4",  # 与 embeddings 配置一致
    input=texts,
)

if response.status_code != 200:
    raise Exception(f"Embedding 失败：{response.code} - {response.message}")

embeddings_list = [item["embedding"] for item in response.output["embeddings"]]

# 构造 insert 方法需要的 data 格式（字典列表）
data = []
for i, (doc, embedding) in enumerate(zip(documents, embeddings_list)):
    data.append({
        "id": i + 1,
        "vector": embedding,
        "text": doc.page_content,
        "source": doc.metadata.get("source", ""),
    })

# 插入数据到 Milvus
result = milvus_client.insert(collection_name=collection_name, data=data)
print(f"插入成功，IDs: {[item['id'] for item in data]}")

# ============================================
# 5. 加载集合并执行搜索
# ============================================
# 创建索引（加载前必须先创建索引）
index_params = milvus_client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    metric_type="COSINE",
    index_type="IVF_FLAT",
    params={"nlist": 1024}
)
milvus_client.create_index(collection_name, index_params)

# 加载集合到内存
milvus_client.load_collection(collection_name)

# 生成查询向量
query = "I had chocalate chip pancakes"
query_response = TextEmbedding.call(
    model="text-embedding-v4",
    input=[query],
)
query_vector = query_response.output["embeddings"][0]["embedding"]

# 执行搜索
results = milvus_client.search(
    collection_name=collection_name,
    data=[query_vector],
    limit=2,
    output_fields=["text", "source"],
)

# 打印结果（包含相似度分数）
print("\n搜索结果:")
for hit in results[0]:
    print(f"  - 分数：{hit['distance']:.4f} | 内容：{hit['entity']['text'][:50]}... (source: {hit['entity']['source']})")
