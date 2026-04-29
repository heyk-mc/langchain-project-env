from langchain_openai import ChatOpenAI
from langchain_qwq import ChatQwen
from zhipuai import ZhipuAI

from agent.env_utils import ALIBABA_API_KEY, ALIBABA_BASE_URL, ZHIPU_API_KEY

# 调用大模型的方式1：使用OpenAI的API
qw_llm1 = ChatOpenAI(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.5
)

# 调用大模型的方式2：使用ChatQwen的API,具备深度思考能力
qw_llm2 = ChatQwen(
    model="qwen3.5-plus",
    api_key=ALIBABA_API_KEY,
    base_url=ALIBABA_BASE_URL,
    temperature=0.5
)


zhipu_llm = ChatOpenAI(
    api_key=ZHIPU_API_KEY
)




