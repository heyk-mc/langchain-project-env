# milvus向量数据库
import warnings

from pymilvus import MilvusClient, DataType, connections, Collection

# 过滤"pkg_resources is deprecated"警告（Milvus客户端依赖的第三方库警告，不影响功能）
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

# 1.初始化milvus客户端
milvus_client = MilvusClient(
    uri="http://localhost:19530",
    user="db_c3569fdc48b38a3",
    password="Cm4~r1FM]f0z+sT;"
)

# 2.创建集合schema
# schema = MilvusClient.create_schema(
#     auto_id=False,  # 关闭自动ID生成
#     enable_dynamic_field=True,  # 开启动态字段功能（允许插入Schema未定义的字段，灵活扩展）
# )
# # 3.创建字段
# schema.add_field(
#     field_name="id",
#     datatype=DataType.INT64,
#     is_primary=True,
# )
#
#
# schema.add_field(
#     field_name="vector",
#     datatype=DataType.FLOAT_VECTOR,
#     dim=1024,
# )
# # 4.创建collection表
# milvus_client.create_collection(
#     collection_name="test_collection",
#     schema=schema,
# )

# collection = Collection(
#     name="test_collection",
#     schema=schema,
#     using="test_collection",     #指定使用的数据库（默认"default"，若创建了自定义库需对应修改）
#     num_shards=2    # 分片数（分布式部署时生效，将数据拆分到2个分片，提升并发/存储能力）
# )

# milvus_client.create_collection(collection)

# 5.为向量字段添加索引
# index_params = MilvusClient.prepare_index_params()
# index_params.add_index(
#     field_name="vector",
#     metric_type="COSINE",
#     index_type="IVF_FLAT",
#     index_name="vector_index",
#     params={
#         "nlist": 1536,
#     }
# )
# milvus_client.create_index(
#     collection_name="test_collection",
#     index_params=index_params,
#     sync = False,
# )

# #查看索引详情
# res = milvus_client.describe_index(
#     collection_name="test_collection",
#     index_name="vector_index",
# )
#
# print(res)

# drop_index：删除指定集合中的指定索引（删除后检索会变回全量扫描，效率降低）
res = milvus_client.drop_index(
    collection_name = "test_collection",  # 集合名称
    index_name = "vector_index"            # 要删除的索引名称
)
# 打印删除结果（成功返回None或True，失败抛出异常）
print(res)

