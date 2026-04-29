# AI 综合实战 - 使用 Milvus 向量数据库存储文档
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient, DataType
from dashscope import TextEmbedding
from agent.env_utils import ALIBABA_API_KEY

# ==================== 1. 加载和分割文档 ====================
textLoader = TextLoader(
    "D:/langchain_project_env/src/agent/docs/word.txt",
    encoding="utf-8"
)
docs = textLoader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)
split = text_splitter.split_documents(docs)
print(f"文档已分割：{len(split)} 个片段")

# ==================== 2. 初始化 Embeddings ====================
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    max_retries=3,
    dashscope_api_key=ALIBABA_API_KEY
)

# ==================== 3. 插入 Milvus 向量数据库 ====================
milvus_client = MilvusClient(
    uri="http://localhost:19530",
    user="db_c3569fdc48b38a3",
    password="Cm4~r1FM]f0z+sT;"
)

collection_name = "doc_qa_db"

# 删除旧集合（如存在）
if milvus_client.has_collection(collection_name):
    milvus_client.drop_collection(collection_name)
    print(f"已删除旧集合：{collection_name}")

# 创建 schema
schema = milvus_client.create_schema(auto_id=False, enable_dynamic_field=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("text", DataType.VARCHAR, max_length=65535)
schema.add_field("source", DataType.VARCHAR, max_length=1024)
milvus_client.create_collection(collection_name=collection_name, schema=schema)

# 创建索引
index_params = milvus_client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    metric_type="COSINE",
    index_type="IVF_FLAT",
    params={"nlist": 60}
)
milvus_client.create_index(collection_name, index_params)

# 加载集合
milvus_client.load_collection(collection_name)
print(f"集合 {collection_name} 已创建并加载")

# 批量生成 embeddings
print(f"正在生成 {len(split)} 个向量...")
texts = [doc.page_content for doc in split]
response = TextEmbedding.call(
    model="text-embedding-v4",
    input=texts,
    api_key=ALIBABA_API_KEY
)
embeddings_list = [item["embedding"] for item in response.output["embeddings"]]
print("向量生成完成!")

# 准备并插入数据
data = []
for i, (doc, embedding) in enumerate(zip(split, embeddings_list)):
    data.append({
        "id": i,
        "vector": embedding,
        "text": doc.page_content,
        "source": doc.metadata.get("source", "")
    })

print(f"正在插入 {len(data)} 条数据...")
result = milvus_client.insert(collection_name=collection_name, data=data)
print(f"插入成功！ID 列表：{result['ids']}")

# ==================== 4. 测试搜索 ====================
print("\n=== 测试搜索 ===")
query = "什么是 LangChain"
print(f"查询：{query}")

query_response = TextEmbedding.call(
    model="text-embedding-v4",
    input=[query],
    api_key=ALIBABA_API_KEY
)
query_vector = query_response.output["embeddings"][0]["embedding"]

results = milvus_client.search(
    collection_name=collection_name,
    data=[query_vector],
    limit=2,
    output_fields=["text"]
)

print(f"搜索结果（找到 {len(results[0])} 条）:")
for hit in results[0]:
    score = hit["distance"]
    text = hit["entity"]["text"][:80]
    print(f"  [相似度：{score:.4f}] {text}...")
