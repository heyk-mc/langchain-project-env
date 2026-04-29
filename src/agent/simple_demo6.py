from pyexpat import model

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY
from pydantic import SecretStr

# 多角色聊天提示词调用大模型
messages = [
    SystemMessage("你是一个翻译专家,请用英语回答问题"),
    HumanMessage("请将以下中文翻译成英文：今天天气很好")
]

model = ChatOpenAI(
    model="qwen3.5-plus", 
    temperature=0.7,
    base_url= ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

resp = model.invoke(messages)
print(resp.content)

