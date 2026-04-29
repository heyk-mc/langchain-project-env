# ====================== 基础日志配置（可选） ======================
# 设置日志级别为DEBUG，便于调试LangSmith的接入和调用过程
# 可看到LangSmith的请求/响应日志，排查接入失败等问题
import logging
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL

logging.basicConfig(level=logging.DEBUG)

# 加载环境变量
load_dotenv()

# ====================== LangSmith 配置 ======================
# 这三个环境变量必须设置
os.environ["LANGSMITH_TRACING"] = "true"  # 启用追踪
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "大模型接入langsmith")
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

# 初始化模型
model = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.7
)

# 创建提示模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个有帮助的助手"),
    ("human", "{input}")
])

# 创建链
chain = prompt | model

# ====================== 执行并追踪 ======================
# 使用 invoke 执行，LangSmith 会自动追踪
response = chain.invoke({"input": "什么是langchain"})
print(response.content)