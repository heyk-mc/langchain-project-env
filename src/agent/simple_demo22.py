# ==============================================================================
# Ollama 本地嵌入模型实战
# 使用 Ollama 运行本地嵌入模型，无需 API Key，数据完全本地化
# ==============================================================================

# 使用 langchain_community 版本而不是 langchain_ollama 版本
# 原因：langchain_ollama 使用 httpx 库，在 Windows 上与 Ollama 服务存在兼容性问题（会导致 502 错误）
# langchain_community 使用 requests 库，工作正常
from langchain_community.embeddings import OllamaEmbeddings
import requests

# ==============================================================================
# 检查 Ollama 服务是否运行
# ==============================================================================
def check_ollama_service(base_url="http://localhost:11434"):
    """检查 Ollama 服务是否可访问"""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            print(f"✓ Ollama 服务运行正常：{base_url}")
            return True
        else:
            print(f"✗ Ollama 服务响应异常：{response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"✗ 无法连接到 Ollama 服务：{base_url}")
        print("  请执行以下命令启动服务：ollama serve")
        return False
    except requests.exceptions.Timeout:
        print(f"✗ 连接 Ollama 服务超时：{base_url}")
        return False

# ==============================================================================
# 初始化 Ollama 嵌入模型
# ==============================================================================
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "nomic-embed-text:latest"  # 高性能嵌入模型，768 维

# 先检查服务是否可用
if check_ollama_service(OLLAMA_BASE_URL):
    # 使用 langchain_community 版本，它使用 requests 库而不是 httpx
    # httpx 在 Windows 上与 Ollama 有兼容性问题
    ollama_embeddings = OllamaEmbeddings(
        model=OLLAMA_MODEL,           # 嵌入模型名称
        base_url=OLLAMA_BASE_URL,     # Ollama 服务地址
    )
else:
    print("\n无法初始化 Ollama 嵌入模型，请检查服务状态")
    print("解决方法:")
    print("  1. 安装 Ollama: https://ollama.ai")
    print("  2. 下载模型：ollama pull nomic-embed-text")
    print("  3. 启动服务：ollama serve")
    ollama_embeddings = None

# ==============================================================================
# 定义待处理的商品评论列表
# 后续可通过嵌入向量进行情感分析、相似度匹配等任务
# ==============================================================================
comments = [
    "这个手机太差了，没有使用价值",        # 负面评论
    "这个手机很棒，非常值得使用",          # 正面评论
    "这个手机没有问题，非常满意",          # 正面评论
    "这个手机很差，非常不满意",            # 负面评论
    "这个手机没有问题，非常"              # 不完整评论（用于测试边界情况）
]

# ==============================================================================
# 批量嵌入多条评论（仅当服务可用时执行）
# ==============================================================================
if ollama_embeddings is not None:
    try:
        print(f"\n开始嵌入 {len(comments)} 条评论...")
        ollama_embeddings_vec = ollama_embeddings.embed_documents(comments)

        print(f"✓ 嵌入完成！")
        print(f"  向量数量：{len(ollama_embeddings_vec)}")
        print(f"  每个向量维度：{len(ollama_embeddings_vec[0])}")
        print(f"  向量示例（前 5 个元素）：{ollama_embeddings_vec[0][:5]}")
    except Exception as e:
        print(f"\n嵌入失败：{e}")
        print("可能原因:")
        print(f"  1. 模型 {OLLAMA_MODEL} 未下载")
        print(f"     解决方法：ollama pull {OLLAMA_MODEL}")
        print(f"  2. 服务未完全启动，请稍后重试")
else:
    print("\n跳过嵌入操作，因为 Ollama 服务不可用")
