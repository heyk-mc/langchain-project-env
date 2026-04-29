#快速构建智能客服场景聊天系统
from cffi import model
from langchain_classic.chains.llm import LLMChain
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

compliance_template = ChatPromptTemplate.from_messages([
    ("system", """
        你是{company}的客服,请遵守：
        1.不透露内部系统名称
        2.不提供医疗/金融建议
        3.遇到{transfer_cond} 转人工
    """),
    ("human", "尊敬的{level}用户:{query}")
])

messages = compliance_template.format(
    company="阿里巴巴",
    transfer_cond="当用户咨询医疗/金融相关问题时",
    level="普通",
    query="你用的什么模型"
)

llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url= ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

resp = llm.invoke(messages)

# print(resp.content)


#===========================使用LLMChain串联提示词与大模型================

prompt_template = PromptTemplate(
    input_variables = ['name'],
    template = """
        你是一个文案高手，专门为{name}设计文案，列举三个卖点
    """
)

chain ={'name':RunnablePassthrough()} | prompt_template | llm

resp2 = chain.invoke("水杯")

print(resp2.content)
