# Milvus 向量数据库 - 带标量过滤的向量检索示例
import random

from pymilvus import MilvusClient

# ============================================
# 1. 初始化 Milvus 客户端
# ============================================
milvus_client = MilvusClient(
    uri="http://localhost:19530",      # Milvus 服务地址
    user="db_c3569fdc48b38a3",          # 数据库用户名
    password="Cm4~r1FM]f0z+sT;"         # 数据库密码
)

# ============================================
# 2. 生成随机查询向量
# ============================================
# 使用列表推导式生成 4 维随机向量，每维值在 [0, 1) 范围内
query_vector = [random.random() for _ in range(4)]

# ============================================
# 3. 执行带标量过滤的向量搜索
# ============================================
res = milvus_client.search(
    collection_name="book_collection",      # 集合名称
    data=[query_vector],                     # 查询向量（批量查询用二维列表）
    filter="category == 'Python'",          # 标量过滤条件（只搜索 Python 类别的书籍）
    limit=3,                                 # 每个向量返回 Top 3 最相似结果
    search_params={"nprobe": 10},           # 搜索参数：探测 10 个聚类（平衡速度与精度）
    output_fields=["title", "price"]         # 返回结果中附加的标量字段
)
print(res)

# ============================================
# 4. 查看索引信息
# ============================================
print(milvus_client.describe_index(
    collection_name="book_collection",
    index_name="book_intro_index"
))

# ============================================
# 5. 查看集合结构信息
# ============================================
print(milvus_client.describe_collection("book_collection"))
