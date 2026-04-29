from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

prompt_template= ChatPromptTemplate.from_template(
    '用100个字解释或介绍这个{concept}'
)

llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url= ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

chain = prompt_template | llm | StrOutputParser()
# chain = prompt_template | llm
resp = chain.stream({"concept":"多线程"})


for chunk in resp:
    print(chunk, end="", flush=True)

# print(chain.invoke({"concept":"多线程"}))
