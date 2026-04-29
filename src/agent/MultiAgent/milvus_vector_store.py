"""
通用 Milvus 向量数据库工具类
支持将任意 CSV/JSON 数据文件向量化并存入 Milvus 服务器

使用示例:
    from agent.MultiAgent.milvus_vector_store import MilvusVectorStore

    # 1. 创建实例
    store = MilvusVectorStore(
        collection_name="my_collection",
        uri="http://localhost:19530",
        user="username",
        password="password"
    )

    # 2. 加载 CSV 数据
    store.load_from_csv("data.csv", text_column="content", metadata_columns=["title", "category"])

    # 3. 搜索
    results = store.search("搜索关键词", k=5)
"""
import asyncio
import csv
import json
import os
from typing import Optional, Union
from pathlib import Path

from langchain_core.documents import Document
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker
from langchain_huggingface import HuggingFaceEmbeddings


class MilvusVectorStore:
    """
    通用 Milvus 向量存储工具类（使用 pymilvus 原生 API）

    功能:
    - 支持 CSV/JSON 数据文件加载
    - 自动使用本地 HuggingFace 嵌入模型（无需 API）
    - 支持自定义文本列和元数据列
    - 向量相似度搜索
    """

    # 默认 Milvus 服务器配置
    DEFAULT_URI = "http://localhost:19530"
    DEFAULT_USER = ""
    DEFAULT_PASSWORD = ""

    # 默认嵌入模型（中文句子嵌入）
    DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

    def __init__(
        self,
        collection_name: str,
        uri: str = DEFAULT_URI,
        user: str = DEFAULT_USER,
        password: str = DEFAULT_PASSWORD,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        drop_old: bool = False
    ):
        """
        初始化 Milvus 向量存储

        Args:
            collection_name: 集合名称
            uri: Milvus 服务器地址
            user: 用户名
            password: 密码
            embedding_model: HuggingFace 嵌入模型名称
            drop_old: 是否删除已存在的集合（谨慎使用）
        """
        self.collection_name = collection_name
        self.uri = uri
        self.user = user
        self.password = password
        self.embedding_model_name = embedding_model
        self.drop_old = drop_old

        self.client = None
        self.embeddings = None
        self._dimension = 512  # 默认维度，会在初始化时更新
        self._initialized = False

    def initialize(self):
        """初始化嵌入模型和 Milvus 连接"""
        if self._initialized:
            return

        # 初始化 HuggingFace 嵌入模型（本地运行，无需 API）
        print(f"正在加载嵌入模型：{self.embedding_model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        # 测试获取维度
        test_embedding = self.embeddings.embed_query("test")
        self._dimension = len(test_embedding)
        print(f"嵌入向量维度：{self._dimension}")

        # 初始化 Milvus 客户端
        print(f"正在连接 Milvus 服务器：{self.uri}")
        self.client = MilvusClient(
            uri=self.uri,
            user=self.user if self.user else None,
            password=self.password if self.password else None
        )

        # 检查集合是否存在
        collections = self.client.list_collections()

        if self.collection_name in collections:
            if self.drop_old:
                print(f"删除已存在的集合：{self.collection_name}")
                self.client.drop_collection(self.collection_name)
                self._create_collection()
            else:
                print(f"使用已存在的集合：{self.collection_name}")
        else:
            self._create_collection()

        self._initialized = True
        print("Milvus 向量存储初始化完成")

    def _create_collection(self):
        """创建新的 Milvus 集合"""
        print(f"创建新集合：{self.collection_name}")

        # 创建集合
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self._dimension,
            metric_type="COSINE",
            auto_id=True
        )
        print(f"集合 {self.collection_name} 创建成功")

    def load_from_csv(
        self,
        csv_path: str,
        text_column: str = "text",
        metadata_columns: Optional[list[str]] = None,
        encoding: str = "utf-8",
        batch_size: int = 100
    ) -> int:
        """
        从 CSV 文件加载数据到向量数据库

        Args:
            csv_path: CSV 文件路径
            text_column: 用作向量嵌入的文本列名
            metadata_columns: 需要保存为元数据的列名列表（如果为 None，则保存除 text_column 外的所有列）
            encoding: 文件编码
            batch_size: 批量加载大小

        Returns:
            加载的文档数量
        """
        self.initialize()

        print(f"正在读取 CSV 文件：{csv_path}")
        documents = []

        with open(csv_path, "r", encoding=encoding) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                text = row.get(text_column, "").strip()
                if not text:
                    continue

                # 构建元数据
                if metadata_columns is None:
                    # 保存除文本列外的所有列
                    metadata = {k: v for k, v in row.items() if k != text_column}
                else:
                    metadata = {k: row.get(k, "") for k in metadata_columns}

                metadata["id"] = i
                metadata["source"] = csv_path
                metadata["original_text"] = text

                doc = Document(page_content=text, metadata=metadata)
                documents.append(doc)

        if documents:
            print(f"读取到 {len(documents)} 条数据，正在向量化并存储...")
            self._add_documents(documents, batch_size=batch_size)
            print("数据加载完成")
            return len(documents)
        else:
            print("警告：没有读取到有效数据")
            return 0

    def _add_documents(self, documents: list[Document], batch_size: int = 100):
        """批量添加文档到向量数据库"""
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            texts = [doc.page_content for doc in batch_docs]
            metadatas = [doc.metadata for doc in batch_docs]

            # 生成嵌入向量
            embeddings = self.embeddings.embed_documents(texts)

            # 准备数据
            data = []
            for text, metadata, embedding in zip(texts, metadatas, embeddings):
                entry = {
                    "vector": embedding,
                    "text": text,
                    "metadata": metadata
                }
                data.append(entry)

            # 插入数据
            self.client.insert(
                collection_name=self.collection_name,
                data=data
            )
            print(f"  已插入 {len(data)} 条数据")

    def search(
        self,
        query: str,
        k: int = 5,
        filter_expr: Optional[str] = None
    ) -> list[dict]:
        """
        向量相似度搜索

        Args:
            query: 搜索查询
            k: 返回结果数量
            filter_expr: Milvus 过滤表达式（可选）

        Returns:
            搜索结果列表，每项包含文本和元数据
        """
        self.initialize()

        print(f"正在搜索：{query}")

        # 生成查询向量
        query_embedding = self.embeddings.embed_query(query)

        # 执行搜索
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embedding],
            limit=k,
            filter=filter_expr,
            output_fields=["*"]  # 获取所有字段
        )

        # 格式化结果 - Milvus 返回的结果结构是 [[{...}]]
        search_results = []
        if results:
            for batch in results:
                for hit in batch:
                    # hit 是一个字典，包含 vector, text, metadata 等字段
                    result = {
                        "text": hit.get("text", hit.get("original_text", "")),
                        "metadata": hit.get("metadata", {}),
                        "score": hit.get("score", 0),
                        "distance": hit.get("distance", 0)
                    }
                    # 如果 metadata 为空，尝试从顶层字段获取
                    if not result["metadata"]:
                        result["metadata"] = {
                            "text1": hit.get("text1", ""),
                            "text2": hit.get("text2", ""),
                            "source": hit.get("source", ""),
                        }
                    search_results.append(result)

        return search_results

    def get_collection_stats(self) -> dict:
        """获取集合统计信息"""
        self.initialize()
        # 使用 get_collection_stats 获取实体数量
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            entity_count = stats.get("row_count", 0) if stats else 0
        except Exception:
            # 如果获取失败，返回未知
            entity_count = "unknown"
        return {
            "collection_name": self.collection_name,
            "entity_count": entity_count,
            "dimension": self._dimension,
        }

    def clear_collection(self):
        """清空集合"""
        self.initialize()
        self.client.drop_collection(self.collection_name)
        print(f"集合 {self.collection_name} 已清空")

    def close(self):
        """关闭连接"""
        if self.client:
            self.client.close()
            print("Milvus 连接已关闭")


# ============ 快捷函数 ============

def create_vector_store(
    collection_name: str,
    uri: str = "http://localhost:19530",
    user: str = "",
    password: str = ""
) -> MilvusVectorStore:
    """
    快捷创建向量存储实例

    Args:
        collection_name: 集合名称
        uri: Milvus 服务器地址
        user: 用户名
        password: 密码

    Returns:
        MilvusVectorStore 实例
    """
    return MilvusVectorStore(
        collection_name=collection_name,
        uri=uri,
        user=user,
        password=password
    )


def load_csv_to_milvus(
    csv_path: str,
    collection_name: str,
    text_column: str = "text",
    metadata_columns: Optional[list[str]] = None,
    uri: str = "http://localhost:19530",
    user: str = "",
    password: str = "",
    drop_old: bool = False
) -> int:
    """
    快捷函数：加载 CSV 到 Milvus

    Args:
        csv_path: CSV 文件路径
        collection_name: 集合名称
        text_column: 文本列名
        metadata_columns: 元数据列名
        uri: Milvus 服务器地址
        user: 用户名
        password: 密码
        drop_old: 是否删除已存在的集合

    Returns:
        加载的文档数量
    """
    store = MilvusVectorStore(
        collection_name=collection_name,
        uri=uri,
        user=user,
        password=password,
        drop_old=drop_old
    )
    return store.load_from_csv(csv_path, text_column, metadata_columns)


def search_in_milvus(
    query: str,
    collection_name: str,
    k: int = 5,
    uri: str = "http://localhost:19530",
    user: str = "",
    password: str = ""
) -> list[dict]:
    """
    快捷函数：在 Milvus 中搜索

    Args:
        query: 搜索查询
        collection_name: 集合名称
        k: 返回结果数量
        uri: Milvus 服务器地址
        user: 用户名
        password: 密码

    Returns:
        搜索结果列表
    """
    store = MilvusVectorStore(
        collection_name=collection_name,
        uri=uri,
        user=user,
        password=password
    )
    return store.search(query, k)


# ============ 使用示例 ============

if __name__ == "__main__":
    # 示例：加载对联 CSV 并搜索
    print("=" * 50)
    print("示例：加载对联 CSV 并搜索")
    print("=" * 50)

    store = MilvusVectorStore(
        collection_name="couplet_demo2",  # 使用新集合名，避免覆盖已有数据
        uri="http://localhost:19530",
        user="db_c3569fdc48b38a3",
        password="Cm4~r1FM]f0z+sT;",
        drop_old=False  # 设置为 True 会删除已有集合重新加载
    )

    # 加载对联 CSV
    csv_file = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "resource",
        "couplet_test.csv"
    )

    count = store.load_from_csv(
        csv_file,
        text_column="text1",  # 使用上联作为检索文本
        metadata_columns=["text1", "text2"]  # 保存上下联为元数据
    )
    print(f"加载了 {count} 副对联")

    # 测试搜索
    print("\n集合统计:", store.get_collection_stats())

    print("\n搜索 '春天':")
    results = store.search("春天", k=3)
    for r in results:
        print(f"  上联：{r['metadata'].get('text1', 'N/A')}")
        print(f"  下联：{r['metadata'].get('text2', 'N/A')}")
        print(f"  分数：{r['distance']}")
        print()

    store.close()
