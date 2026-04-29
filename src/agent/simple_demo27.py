# milvus模拟图书场景
import random

from huggingface_hub.cli.inference_endpoints import describe
from pymilvus import MilvusClient, FieldSchema, DataType, CollectionSchema
from streamlit.elements import metric

# 1.初始化milvus客户端
milvus_client = MilvusClient(
    uri="http://localhost:19530",
    user="db_c3569fdc48b38a3",
    password="Cm4~r1FM]f0z+sT;"
)

# # 定义集合的字段列表（包含主键、标量字段、向量字段）
# field1 = [
#     # 主键字段：图书ID（自动生成）
#     FieldSchema(name="book_id", dtype=DataType.INT64, is_primary=True, auto_id=True),
#     # 标量字段：图书标题（字符串类型，最大长度200）
#     FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=200),
#     # 标量字段：图书分类（如Python/Java，字符串类型）
#     FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
#     # 标量字段：图书价格（浮点型，保留2位小数）
#     FieldSchema(name="price", dtype=DataType.DOUBLE),
#     # 向量字段：图书简介的嵌入向量（4维，实际场景需匹配嵌入模型维度如768）
#     FieldSchema(name="book_intro", dtype=DataType.FLOAT_VECTOR, dim=4)
# ]
#
# schema = CollectionSchema(
#     field1,
#     description="图书集合",
#     enable_dynamic_field=True,    # 开启动态字段（允许在运行时添加新字段）
# )
#
# collection = milvus_client.create_collection(collection_name="book_collection", schema=schema, )
#
# #生成并插入批量数据
# #生成1000本图书
# num_books = 1000
# #图书分类列表
# category = ["Python", "Java", "C++", "C#", "Ruby", "Go", "PHP", "JavaScript", "Swift", "Kotlin"]
# # 图书标题前缀（用于随机生成）
# titles = ["Java基础", "Python基础", "C++基础", "C#基础", "Ruby基础", "Go基础", "PHP基础", "JavaScript基础", "Swift基础", "Kotlin基础"]
#
# #初始化数据
# data = []
# for i in range(num_books):
#     data.append({
#         "title": f"{random.choice(titles)}_{i}",    # 随机标题+序号（如Python基础_123）
#         "category": random.choice(category),
#         "price": round(random.uniform(10, 100), 2),
#         "book_intro": [random.random() for _ in range(4)]
#     })
#
# insert_res = milvus_client.insert(collection_name="book_collection", data=data)
# print(f"数据插入：{len(insert_res['ids'])}条")

# 维向量字段添加索引
# index_params = MilvusClient.prepare_index_params()
# index_params.add_index(
#     field_name="book_intro",
#     metric_type="L2",
#     index_type="IVF_FLAT",
#     index_name="book_intro_index",
#     params={
#         "nlist": 128,
#     }
# )
# milvus_client.create_index(
#     collection_name="book_collection",
#     index_params=index_params,
#     sync=False,
# )


# 执行带过滤条件的向量相似性检索
#加载集合到内存（检索前必须执行，索引和数据需加载到内存才能生效）
milvus_client.load_collection(collection_name="book_collection")

# 生成查询向量：随机生成四维向量（模拟用户输入的“图书简介”转换后的向量）
query_vector = [random.random() for _ in range(4)]

#执行向量检索
res = milvus_client.search(
    collection_name="book_collection",  #目标集合名
    data=[query_vector],    #查询向量（这里是一个列表，包含一个查询向量）
    filter="category == 'Python'",  # 过滤条件（这里只检索Python分类的图书）
    limit=5,    # 返回的相似度最高的5条记录
    search_params={"nprobe": 10},  # 搜索参数（这里设置为10个近邻）
    output_fields=["title", "category", "price"]  # 输出的字段（这里只输出标题、分类、价格）
)

print(res)

# 格式化输出Python分类的检索结果
print("\nPython相关的结果")
for item in res[0]: # res是二维列表，res[0]对应第一个查询向量的结果
    print(f"id: {item['book_id']}")                  # 图书ID（主键）
    print(f"距离: {item['distance']:.4f}")      # 向量距离（越小相似度越高）
    print(f"标题: {item['entity']['title']}")   # 图书标题
    print(f"价格: {item['entity']['price']:.2f}") # 图书价格
    print("_" * 30 )                            # 分隔线，提升可读性













