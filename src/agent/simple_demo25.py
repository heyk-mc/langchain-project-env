
from attr.validators import max_len
# milvus向量数据库创建collection表

from pymilvus import FieldSchema, DataType, Collection, CollectionSchema, MilvusClient, connections
from pymilvus.orm import collection

# 连接 Milvus 客户端
# 使用 Zilliz Cloud 或启用了认证的 Milvus 服务
# milvus_client = MilvusClient(
#     uri="http://localhost:9091",
#     user="db_c3569fdc48b38a3",
#     password="Cm4~r1FM]f0z+sT;"
# )

conn = connections.connect(
    host="127.0.0.1",
    port="19530",
    user="db_c3569fdc48b38a3",
    password="Cm4~r1FM]f0z+sT;"
)

#定义collection的字段结构
field1 = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
    # FLOAT_VECTOR 嵌入向量的标准数据类型
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1536),
    # #标量字段，用于过滤/检索
    # FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
]

#创建collection的schema, 等价于数据库表结构
#enable_dynamic_field=True - 开启动态字段功能（允许插入Schema未定义的字段，灵活扩展）
collection_schema = CollectionSchema(field1, name="demo向量库", enable_dynamic_field=True, collection_name="demo")

#创建collection， 等价于创建数据库表
collection_obj = Collection(
    name="product",
    schema=collection_schema,
    using="default",     #指定使用的数据库（默认"default"，若创建了自定义库需对应修改）
    num_shards=2    # 分片数（分布式部署时生效，将数据拆分到2个分片，提升并发/存储能力）
)

# 5.为向量字段添加索引
index_params = MilvusClient.prepare_index_params()
index_params.add_index(
    field_name="vector",
    metric_type="COSINE",
    index_type="IVF_FLAT",
    index_name="vector_index",
    params={
        "nlist": 1536,
    }
)
conn.create_index(
    collection_name="test_collection",
    index_params=index_params,
    sync = False,
)

#查看索引详情
res = conn.describe_index(
    collection_name="test_collection",
    index_name="vector_index",
)

print(res)



