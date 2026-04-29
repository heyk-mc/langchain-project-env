from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

#使用JSON格式解析器

llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url=ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

parser = JsonOutputParser()

prompt = PromptTemplate.from_template(
    """
        使用Json格式返回结果
        {{
            "answer": "答案文本",
            "confidence": 置信度(0-1)
        }}
        问题:{question}
    """
)

chain = prompt | llm | parser

result = chain.invoke({"question":"珠穆朗玛峰的高度是多少？"})

print(result)

print(f"答案: {result["answer"]}, 置信度: {result["confidence"]}")




