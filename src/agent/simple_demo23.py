# 缓存嵌入模型
# ==============================================================================
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_community.embeddings import OllamaEmbeddings

# 1.创建本地缓存对象存储文件

file_store = LocalFileStore("./cache", )

ollama_embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest",  # 嵌入模型名称
    base_url="http://localhost:11434",  # Ollama 服务地址
)

# 2.组合嵌入模型与缓存对象存储文件
cache = CacheBackedEmbeddings.from_bytes_store(
    underlying_embeddings=ollama_embeddings,
    document_embedding_cache=file_store,
    namespace='my_namespace'
)
# 3.测试缓存结果
vector1 = cache.embed_documents(["如何使用 langchain？"])
vector2 = cache.embed_documents(["如何使用 langchain？"])
print(vector1 == vector2)

# # ------------------------ 方式3：带TTL的Redis缓存（适合分布式/生产环境） ------------------------
# from langchain.storage import RedisStore  # 导入Redis存储类（用于Redis缓存）
# from redis import Redis                   # 导入Redis客户端，用于连接Redis服务
#
# # 1. 创建Redis客户端，连接本地Redis服务（host=localhost，端口=6379，默认无密码）
# redis_client = Redis(host="localhost", port=6379)
#
# # 2. 创建Redis缓存存储对象，设置TTL（过期时间）为86400秒（24小时）
# # RedisStore：将缓存的嵌入向量存储在Redis中，支持分布式部署，TTL自动清理过期缓存
# redis_storage = RedisStore(redis_client, ttl = 86400)  # ttl=86400 表示缓存24小时后自动过期
#
# # 3. 组合嵌入模型与Redis缓存（适配分布式场景）
# cache = CacheBackedEmbeddings.from_bytes_store(
#     underlying_embeddings=embedding_model,    # 底层嵌入模型（同上）
#     document_embedding_store= redis_storage,  # 文档嵌入缓存：指定使用Redis存储对象
#     namespace="my_namespace"                  # 缓存命名空间：隔离不同项目的Redis缓存
# )
