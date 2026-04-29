from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.env_utils import ALIBABA_BASE_URL, ALIBABA_API_KEY

# llm = ChatOpenAI(
#     model="qwen3.5-plus",
#     temperature=0.7,
#     base_url=ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
#     api_key=SecretStr(ALIBABA_API_KEY),
# )

# # 实例化逗号分隔列表的输出解析器
# output_parser = CommaSeparatedListOutputParser()
#
# format_instructions = output_parser.get_format_instructions()
#
# prompt = ChatPromptTemplate.from_template("""
#     分析以下商品评论，按指定格式返回结果：
#     评论内容：{review}
#     格式要求:{format_instructions}
# """)
#
# # 部分填充格式要求
# prompt = prompt.partial(format_instructions=format_instructions)
#
# print(prompt.format_prompt(review="这是一条评论，"))

llm = ChatOpenAI(
    model="qwen3.5-plus",
    temperature=0.7,
    base_url=ALIBABA_BASE_URL,  # 指定大模型服务的接口地址（阿里云通义千问兼容OpenAI格式的接口）
    api_key=SecretStr(ALIBABA_API_KEY),
)

parser = CommaSeparatedListOutputParser()

format_instructions = parser.get_format_instructions()

prompt = PromptTemplate(
    input_variables=["review"],
    template="分析以下商品评论，按指定格式返回结果：\n评论内容：{review}\n格式要求:{format_instructions}",
)

prompt = prompt.partial(format_instructions=format_instructions)

chain = prompt | llm | parser

for chunk in chain.stream({"review":"这个商品很不错"}):
    print(chunk, end="", flush=True)

# print(chain.invoke({"review":"这个商品很不错"}))

# print(chain.stream({"review":"这个商品很不错"}))
