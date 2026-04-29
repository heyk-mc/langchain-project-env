#灵活构建聊天提示词模板（动态变量+消息组合）
from cffi import model
from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

system_template = SystemMessagePromptTemplate.from_template("你是一个{role},请用{language}回答问题")

user_template = HumanMessagePromptTemplate.from_template("{question}")

#按对话顺序组合消息
prompt = ChatPromptTemplate.from_messages([system_template, user_template])

messages = prompt.format(role="翻译专家", language="英语", question="请将以下中文翻译成英文：今天天气很好")

model = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url= ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

print(model.invoke(messages).content)
