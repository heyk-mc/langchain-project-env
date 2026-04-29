# 将任意 python 函数转换为符合 runnable 协议的对象，实现自定义逻辑与 langchain 规范的无缝集成
import sys
import io

# 修复 Windows 控制台输出编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

# 构建文本清洗链
text_clean_chain = (
    # 去除字符串首尾的空格、换行、制表符等
    RunnableLambda(lambda doc: doc.strip())
    # 管道符，将前一步的输出，作为后一步的输入
    |
    # 将字符串转为小写
    RunnableLambda(lambda doc: doc.lower())
)

# resp = text_clean_chain.invoke("   Hello World!  ")
# print(resp)

#=====================带内容过滤的 LLM 调用链========================
def filter_content(text: str) -> str:
    """
    敏感词过滤函数：将文本中的'暴力'替换为'**'

    Args:
        text(str):用户传入的原始文本

    Returns:
        str: 过滤后的文本
    """
    return text.replace("暴力", "**")

# 初始化 llm
model = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 创建提示模板 - 告诉 LLM 要做什么
prompt = ChatPromptTemplate.from_template("请复述以下内容（不要添加任何解释）：{text}")

chain = (
    # 从输入字典中提取"user_input"字段的值
    RunnableLambda(lambda doc: doc["user_input"])
    # 管道符，传递数据
    |
    # 调用自定义过滤函数处理文本
    RunnableLambda(filter_content)
    # 将过滤后的文本包装成字典，供 prompt 使用
    | RunnableLambda(lambda text: {"text": text})
    |
    # 填充 prompt 模板
    prompt
    |
    # 调用大模型处理文本
    model
    # 将 AI 返回的 AIMessage 对象转为纯字符串
    | StrOutputParser()
)

resp = chain.invoke({"user_input": "暴力内容"})
# 预期输出：**内容
print(resp)
