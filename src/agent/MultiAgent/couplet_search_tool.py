"""
对联搜索工具 - 基于 Milvus 向量数据库
使用 milvus_vector_store 模块提供的向量化搜索功能
"""
from langchain_core.tools import tool
from agent.MultiAgent.milvus_vector_store import MilvusVectorStore


# Milvus 服务器配置
MILVUS_URI = "http://localhost:19530"
MILVUS_USER = "db_c3569fdc48b38a3"
MILVUS_PASSWORD = "Cm4~r1FM]f0z+sT;"
COLLECTION_NAME = "couplet_demo"


@tool
def search_couplet(query: str, k: int = 3) -> str:
    """搜索与查询主题相关的对联

    Args:
        query: 搜索关键词，如"春天"、"新年"、"婚庆"等
        k: 返回结果数量，默认为 3

    Returns:
        匹配的对联文本，格式为"上联：xxx 下联：xxx"
    """
    try:
        # 创建向量存储实例
        store = MilvusVectorStore(
            collection_name=COLLECTION_NAME,
            uri=MILVUS_URI,
            user=MILVUS_USER,
            password=MILVUS_PASSWORD
        )

        # 搜索对联
        results = store.search(query, k)

        if not results:
            return "未找到匹配的对联"

        # 格式化输出
        result_lines = []
        for i, r in enumerate(results, 1):
            text1 = r["metadata"].get("text1", r.get("text", ""))
            text2 = r["metadata"].get("text2", "")
            score = r.get("distance", 0)
            result_lines.append(f"{i}. 上联：{text1} | 下联：{text2} (相似度：{score:.2f})")

        return "\n".join(result_lines)
    except Exception as e:
        return f"搜索对联时出错：{str(e)}"


# 异步版本（如果需要异步调用）
async def search_couplet_async(query: str, k: int = 3) -> str:
    """异步版本的 search_couplet 工具"""
    # 由于当前实现是同步的，这里直接调用同步版本
    return search_couplet.invoke({"query": query, "k": k})


if __name__ == "__main__":
    # 测试代码
    print("测试对联搜索:")
    result = search_couplet.invoke({"query": "春天", "k": 3})
    print(result)

    print("\n" + "=" * 50)
    print("测试对联搜索:")
    result = search_couplet.invoke({"query": "山水", "k": 3})
    print(result)
