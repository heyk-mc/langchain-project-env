#大模型输出修复机制：OutputFixingParser
from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import SecretStr, BaseModel

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY
from agent.simple_demo10 import chain

#绑定模型
llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url=ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

class Actor(BaseModel):
    name: str
    film_names: list[str]

#创建原始结构化解析器
parser = PydanticOutputParser(pydantic_object=Actor)

#用OutputFixingParser包装原始解析器，赋予解析器修复能力，提升项目的鲁棒性
output_fixing_parser = OutputFixingParser.from_llm(parser=parser, llm=llm, max_retries=3)

#模拟项目中可能出现的大模型错误格式输出
error_output = "name: 张三, film_names: ['电影1', '电影2']"

# 解析错误输出
result = output_fixing_parser.parse(error_output)
print(result)
print(result.model_dump())


