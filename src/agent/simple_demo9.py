from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

#=======使用langchainLCEL管道符快速串联组件，实现[提示模板]->大模型]->输出解析器一站式流程=======

prompt_template = PromptTemplate.from_template(
    "你是一位IT助手,请回答用户关于IT的问题{question}"
)

llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url= ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

output_parser = StrOutputParser()

# 执行流程：prompt（填充变量生成完整提示词）→ model（接收提示词调用大模型）→ parse（解析模型返回结果为纯字符串）
chain = prompt_template | llm | output_parser

resp = chain.invoke({"question":"你用的什么模型"})

print(resp)