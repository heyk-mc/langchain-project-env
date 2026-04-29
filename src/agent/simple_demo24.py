# 缓存嵌入模型结果进阶
import time

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_community.embeddings import DashScopeEmbeddings

from agent.env_utils import ALIBABA_API_KEY

# 1.创建阿里云文本嵌入模型
embeddings = DashScopeEmbeddings(model="text-embedding-v4", max_retries=3, dashscope_api_key=ALIBABA_API_KEY)
# 2.创建缓存对象存储文件
file_store = LocalFileStore("./cache.json")
# 3.组合嵌入模型与缓存对象存储文件
cache = CacheBackedEmbeddings.from_bytes_store(underlying_embeddings=embeddings, document_embedding_cache=file_store,
                                               query_embedding_cache=file_store, namespace="my_namespace2")

# 4.定义测试文本
text = ["我爱你"]

# 5.测试缓存结果
# start1 = time.time()
# vector1 = cache.embed_documents(text)
# print(f"首次调用嵌入向量维度{len(vector1[0])}")
# end1 = time.time()
# print(f"首次调用耗时{end1 - start1}")
#
# vector2 = cache.embed_documents(text)
# print(f"再次调用嵌入向量维度{len(vector2[0])}")
# end2 = time.time()
# print(f"再次调用耗时{end2 - end1}")


# ------------------------ 【执行段】演示：用户查询嵌入（embed_query）不走缓存 ------------------------

text2 = "你好"
# 记录首次调用开始时间
start1 = time.time()
# 第一次调用embed_query（单文本嵌入，注：原代码传入列表，实际应传入单个字符串，此处保留原逻辑）：
# embed_query默认不走document_embedding_cache缓存，每次都调用阿里云API计算向量
r1 = cache.embed_query(text2)
# 打印用户查询文本嵌入向量的维度
print(f"首次调用嵌入维度:{len(r1)}")
# 记录首次调用结束时间
end1 = time.time()
# 打印首次调用耗时（每次都包含API调用时间，耗时较长）
print(f"首次调用耗时:{end1-start1}")

# 第二次调用embed_query：同样不走缓存，重新调用阿里云API计算向量
r2 = cache.embed_query(text2)
# 验证两次调用结果一致性（向量计算结果理论上相等，但均为实时计算）
print(f"二次调用结果相等: {r1 == r2}")
end2 = time.time()
# 打印二次调用耗时（仍为API调用时间，无缓存提速效果）
print(f"二次调用耗时:{end2-end1}")
